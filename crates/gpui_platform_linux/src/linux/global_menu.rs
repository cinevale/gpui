//! The app's menus in the desktop's global menu bar (feature `global-menu`): served over D-Bus as
//! `com.canonical.dbusmenu` at [`MENU_PATH`] under the bus name [`service_name`], from gpui's [`DbusMenuTree`], and
//! announced for each window: on X11 to the `com.canonical.AppMenu.Registrar` (KDE, Unity, MATE and XFCE's appmenu
//! plugins), on Wayland through KDE's `org_kde_kwin_appmenu`. A click comes back to the event loop as
//! [`SystemPowerEvent::MenuItem`] and runs the item's action there.
//!
//! Threads: the D-Bus connection lives in a task on the background executor, owned here and dropped with the
//! platform. The tree is shared with it behind a mutex held only to read or replace it.
//!
//! Not built or run on a Linux machine yet (written on macOS, where this crate doesn't compile): build with
//! `--features global-menu` and try it on KDE before relying on it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ashpd::zbus::{self, interface, object_server::SignalEmitter};
use calloop::channel::Sender;
use gpui::{
    Action, BackgroundExecutor, DbusMenuLayout, DbusMenuProps, DbusMenuTree, Keymap, Menu, Task,
};
use zvariant::{ObjectPath, OwnedValue, StructureBuilder, Value};

use crate::linux::platform::SystemPowerEvent;

/// Where the menu is served.
pub(crate) const MENU_PATH: &str = "/MenuBar";

/// The bus name the menu is served under: known before the connection is, so a window can announce it at once.
pub(crate) fn service_name() -> String {
    format!("org.gpui.AppMenu.p{}", std::process::id())
}

type SharedTree = Arc<Mutex<Option<DbusMenuTree>>>;

/// The global menu: the tree served, the connection once made, windows waiting for it to register.
#[derive(Default)]
pub(crate) struct GlobalMenu {
    tree: SharedTree,
    connection: Arc<OnceLock<zbus::Connection>>,
    waiting_windows: Arc<Mutex<Vec<u32>>>,
    revision: u32,
    server: Option<Task<()>>,
}

/// A keystroke sequence as dbusmenu writes a shortcut: each keystroke's modifiers, then its key.
fn shortcut_of(keymap: &Keymap, action: &dyn Action) -> Vec<Vec<String>> {
    let Some(binding) = keymap.bindings_for_action(action).last() else {
        return Vec::new();
    };
    binding
        .keystrokes()
        .iter()
        .map(|keystroke| {
            let m = keystroke.modifiers();
            let mut parts = Vec::new();
            for (on, name) in [
                (m.control, "Control"),
                (m.alt, "Alt"),
                (m.shift, "Shift"),
                (m.platform, "Super"),
            ] {
                if on {
                    parts.push(name.to_owned());
                }
            }
            parts.push(keystroke.key().to_owned());
            parts
        })
        .collect()
}

impl GlobalMenu {
    /// Serves `menus` (starting the D-Bus service the first time), and tells the desktop they changed.
    pub(crate) fn install(
        &mut self,
        menus: &[Menu],
        keymap: &Keymap,
        executor: &BackgroundExecutor,
        clicks: &Sender<SystemPowerEvent>,
    ) {
        self.revision = self.revision.wrapping_add(1);
        let tree = DbusMenuTree::new(menus, self.revision, &|action| shortcut_of(keymap, action));
        *self.tree.lock().unwrap_or_else(PoisonError::into_inner) = Some(tree);
        if self.server.is_none() {
            let (tree, connection, waiting) = (
                Arc::clone(&self.tree),
                Arc::clone(&self.connection),
                Arc::clone(&self.waiting_windows),
            );
            let clicks = clicks.clone();
            self.server = Some(executor.spawn(async move {
                if let Err(error) = serve(tree, clicks, &connection, &waiting).await {
                    log::info!("no global menu bar (the in-window one shows): {error:?}");
                }
            }));
            return;
        }
        let (connection, revision) = (Arc::clone(&self.connection), self.revision);
        executor
            .spawn(async move {
                if let Some(connection) = connection.get() {
                    if let Err(error) = layout_updated(connection, revision).await {
                        log::debug!("global menu: couldn't announce the change: {error:?}");
                    }
                }
            })
            .detach();
    }

    /// An X11 window's menu is this app's (the registrar is told once the connection is up).
    pub(crate) fn register_x11_window(&self, window: u32, executor: &BackgroundExecutor) {
        match self.connection.get() {
            Some(connection) => {
                let connection = connection.clone();
                executor
                    .spawn(async move {
                        if let Err(error) = register(&connection, window).await {
                            log::debug!("global menu: no AppMenu registrar: {error:?}");
                        }
                    })
                    .detach();
            }
            None => self
                .waiting_windows
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(window),
        }
    }

    /// The action of item `id`, for a click that came back.
    pub(crate) fn action(&self, id: i32) -> Option<Box<dyn Action>> {
        self.tree
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()?
            .action(id)
    }
}

async fn serve(
    tree: SharedTree,
    clicks: Sender<SystemPowerEvent>,
    connection: &OnceLock<zbus::Connection>,
    waiting: &Mutex<Vec<u32>>,
) -> zbus::Result<()> {
    let built = zbus::connection::Builder::session()
        .name(service_name())
        .serve_at(MENU_PATH, MenuBar { tree, clicks })
        .build()
        .await?;
    let built = connection.get_or_init(|| built);
    let windows = std::mem::take(&mut *waiting.lock().unwrap_or_else(PoisonError::into_inner));
    for window in windows {
        if let Err(error) = register(built, window).await {
            log::debug!("global menu: no AppMenu registrar: {error:?}");
        }
    }
    // The connection serves from its own tasks; this one waits for nothing more.
    std::future::pending::<()>().await;
    Ok(())
}

async fn register(connection: &zbus::Connection, window: u32) -> zbus::Result<()> {
    connection
        .call_method(
            Some("com.canonical.AppMenu.Registrar"),
            "/com/canonical/AppMenu/Registrar",
            Some("com.canonical.AppMenu.Registrar"),
            "RegisterWindow",
            &(window, ObjectPath::from_static_str_unchecked(MENU_PATH)),
        )
        .await?;
    Ok(())
}

async fn layout_updated(connection: &zbus::Connection, revision: u32) -> zbus::Result<()> {
    let iface = connection
        .object_server()
        .interface::<_, MenuBar>(MENU_PATH)
        .await?;
    MenuBar::layout_updated(iface.signal_emitter(), revision, 0).await
}

/// An item's properties, the ones asked for (none named: all), as dbusmenu names them.
fn properties(props: &DbusMenuProps, names: &[String]) -> HashMap<String, OwnedValue> {
    let wanted = |name: &str| names.is_empty() || names.iter().any(|n| n == name);
    let mut map: HashMap<String, OwnedValue> = HashMap::new();
    let mut put = |name: &str, value: Value<'_>| {
        if wanted(name) {
            if let Ok(value) = OwnedValue::try_from(value) {
                map.insert(name.to_owned(), value);
            }
        }
    };
    if let Some(label) = &props.label {
        put("label", Value::from(label.as_str()));
    }
    if !props.enabled {
        put("enabled", Value::from(false));
    }
    if props.separator {
        put("type", Value::from("separator"));
    }
    if let Some(checked) = props.checked {
        put("toggle-type", Value::from("checkmark"));
        put("toggle-state", Value::from(i32::from(checked)));
    }
    if props.submenu {
        put("children-display", Value::from("submenu"));
    }
    if !props.shortcut.is_empty() {
        put("shortcut", Value::from(props.shortcut.clone()));
    }
    map
}

/// An item and its children as dbusmenu's `(ia{sv}av)`.
fn layout_value(layout: &DbusMenuLayout, names: &[String]) -> zvariant::Result<OwnedValue> {
    let children = layout
        .children
        .iter()
        .map(|child| layout_value(child, names))
        .collect::<zvariant::Result<Vec<OwnedValue>>>()?;
    let structure = StructureBuilder::new()
        .add_field(layout.id)
        .add_field(properties(&layout.props, names))
        .add_field(children)
        .build()?;
    OwnedValue::try_from(Value::from(structure))
}

/// The top of a `GetLayout` reply: `(ia{sv}av)` (its children are the same, each in a variant).
#[derive(serde::Serialize, zvariant::Type)]
struct LayoutReply {
    id: i32,
    properties: HashMap<String, OwnedValue>,
    children: Vec<OwnedValue>,
}

/// The dbusmenu object.
struct MenuBar {
    tree: SharedTree,
    clicks: Sender<SystemPowerEvent>,
}

impl MenuBar {
    fn with_tree<T>(&self, f: impl FnOnce(&DbusMenuTree) -> Option<T>) -> Option<T> {
        self.tree
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .and_then(f)
    }
}

#[interface(name = "com.canonical.dbusmenu")]
impl MenuBar {
    /// The tree under `parent_id`, `recursion_depth` levels down (-1: all), with the properties named (none: all).
    fn get_layout(
        &self,
        parent_id: i32,
        recursion_depth: i32,
        property_names: Vec<String>,
    ) -> zbus::fdo::Result<(u32, LayoutReply)> {
        let (revision, layout) = self
            .with_tree(|tree| Some((tree.revision(), tree.layout(parent_id, recursion_depth)?)))
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("no item {parent_id}")))?;
        let children = layout
            .children
            .iter()
            .map(|child| layout_value(child, &property_names))
            .collect::<zvariant::Result<Vec<OwnedValue>>>()
            .map_err(|e| zbus::fdo::Error::Failed(e.to_string()))?;
        Ok((
            revision,
            LayoutReply {
                id: layout.id,
                properties: properties(&layout.props, &property_names),
                children,
            },
        ))
    }

    fn get_group_properties(
        &self,
        ids: Vec<i32>,
        property_names: Vec<String>,
    ) -> Vec<(i32, HashMap<String, OwnedValue>)> {
        self.with_tree(|tree| {
            Some(
                ids.iter()
                    .filter_map(|&id| Some((id, properties(tree.props(id)?, &property_names))))
                    .collect(),
            )
        })
        .unwrap_or_default()
    }

    fn get_property(&self, id: i32, name: String) -> zbus::fdo::Result<OwnedValue> {
        self.with_tree(|tree| properties(tree.props(id)?, &[name.clone()]).remove(&name))
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("no property {name} on {id}")))
    }

    /// A click (`clicked`) runs the item's action on the event loop; other events mean nothing here.
    fn event(&self, id: i32, event_id: String, _data: OwnedValue, _timestamp: u32) {
        if event_id == "clicked" && self.clicks.send(SystemPowerEvent::MenuItem(id)).is_err() {
            log::debug!("global menu: the app is gone");
        }
    }

    fn event_group(&self, events: Vec<(i32, String, OwnedValue, u32)>) -> Vec<i32> {
        for (id, event_id, data, timestamp) in events {
            self.event(id, event_id, data, timestamp);
        }
        Vec::new()
    }

    /// The menus are always up to date: nothing to rebuild before one opens.
    fn about_to_show(&self, _id: i32) -> bool {
        false
    }

    fn about_to_show_group(&self, _ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        (Vec::new(), Vec::new())
    }

    #[zbus(property)]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property)]
    fn text_direction(&self) -> String {
        "ltr".to_owned()
    }

    #[zbus(property)]
    fn status(&self) -> String {
        "normal".to_owned()
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> Vec<String> {
        Vec::new()
    }

    #[zbus(signal)]
    async fn layout_updated(
        emitter: &SignalEmitter<'_>,
        revision: u32,
        parent: i32,
    ) -> zbus::Result<()>;
}
