//! The app's menus as a `com.canonical.dbusmenu` tree (version 3), for a Linux desktop's global menu bar (KDE's,
//! and others' through the AppMenu registrar). Platform-independent and without I/O: the Linux platform serves this
//! tree over D-Bus, answers layout requests from it, and runs the action of the item clicked.
//!
//! Item ids come from each item's place by name (`Playback/Program/Program 2`), so an id names the same item across
//! rebuilds of the menus (a menu open while they change, or a click racing an update, still reaches what it showed);
//! an id that no longer exists does nothing.

use crate::{Action, Menu, MenuItem};

/// What the desktop shows for one item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbusMenuProps {
    /// The text, with `_` doubled (dbusmenu reads a single one as a mnemonic); `None` for a separator and the root.
    pub label: Option<String>,
    /// Whether it can be chosen.
    pub enabled: bool,
    /// A separator line.
    pub separator: bool,
    /// A checkmark item, and whether it's checked.
    pub checked: Option<bool>,
    /// Opens a submenu.
    pub submenu: bool,
    /// Its shortcut, as dbusmenu writes it: each keystroke's modifiers then key (`[["Control", "q"]]`).
    pub shortcut: Vec<Vec<String>>,
}

/// One item of the tree, with its children in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbusMenuLayout {
    /// Its id (0: the root, the menu bar).
    pub id: i32,
    /// What it shows.
    pub props: DbusMenuProps,
    /// Its children (empty past the depth asked for).
    pub children: Vec<DbusMenuLayout>,
}

struct Node {
    id: i32,
    props: DbusMenuProps,
    children: Vec<usize>,
    action: Option<Box<dyn Action>>,
}

/// The menus as a dbusmenu tree.
pub struct DbusMenuTree {
    nodes: Vec<Node>,
    revision: u32,
}

/// A label as dbusmenu shows it: an underscore is doubled (one alone marks a mnemonic).
fn label(name: &str) -> String {
    name.replace('_', "__")
}

/// A stable id for an item at `path`: positive, never 0 (the root), the same for the same path.
fn id_for(path: &str, taken: &[i32]) -> i32 {
    // FNV-1a, folded into positive i32; a clash moves on to the next free id.
    let mut hash: u32 = 0x811c_9dc5;
    for byte in path.bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let mut id = i32::try_from(hash & 0x7fff_ffff).unwrap_or(1).max(1);
    while taken.contains(&id) {
        id = id.checked_add(1).unwrap_or(1);
    }
    id
}

impl DbusMenuTree {
    /// The tree for `menus` at `revision` (raise it with every rebuild); `shortcut` gives an action's shortcut in
    /// dbusmenu's form (empty for none).
    pub fn new(
        menus: &[Menu],
        revision: u32,
        shortcut: &dyn Fn(&dyn Action) -> Vec<Vec<String>>,
    ) -> Self {
        let mut tree = Self {
            nodes: vec![Node {
                id: 0,
                props: DbusMenuProps {
                    label: None,
                    enabled: true,
                    separator: false,
                    checked: None,
                    submenu: true,
                    shortcut: Vec::new(),
                },
                children: Vec::new(),
                action: None,
            }],
            revision,
        };
        let mut taken = vec![0];
        for menu in menus {
            let child = tree.add_menu(menu, "", &mut taken, shortcut);
            tree.nodes[0].children.push(child);
        }
        tree
    }

    fn add_menu(
        &mut self,
        menu: &Menu,
        parent_path: &str,
        taken: &mut Vec<i32>,
        shortcut: &dyn Fn(&dyn Action) -> Vec<Vec<String>>,
    ) -> usize {
        let path = format!("{parent_path}/{}", menu.name);
        let id = id_for(&path, taken);
        taken.push(id);
        let index = self.nodes.len();
        self.nodes.push(Node {
            id,
            props: DbusMenuProps {
                label: Some(label(&menu.name)),
                enabled: !menu.disabled,
                separator: false,
                checked: None,
                submenu: true,
                shortcut: Vec::new(),
            },
            children: Vec::new(),
            action: None,
        });
        for (n, item) in menu.items.iter().enumerate() {
            let child = match item {
                MenuItem::Submenu(sub) => Some(self.add_menu(sub, &path, taken, shortcut)),
                MenuItem::Separator => {
                    let id = id_for(&format!("{path}/#{n}"), taken);
                    taken.push(id);
                    self.nodes.push(Node {
                        id,
                        props: DbusMenuProps {
                            label: None,
                            enabled: true,
                            separator: true,
                            checked: None,
                            submenu: false,
                            shortcut: Vec::new(),
                        },
                        children: Vec::new(),
                        action: None,
                    });
                    Some(self.nodes.len() - 1)
                }
                MenuItem::Action {
                    name,
                    action,
                    checked,
                    disabled,
                    ..
                } => {
                    let id = id_for(&format!("{path}/{name}"), taken);
                    taken.push(id);
                    self.nodes.push(Node {
                        id,
                        props: DbusMenuProps {
                            label: Some(label(name)),
                            enabled: !disabled,
                            separator: false,
                            checked: checked.then_some(true),
                            submenu: false,
                            shortcut: shortcut(action.as_ref()),
                        },
                        children: Vec::new(),
                        action: Some(action.boxed_clone()),
                    });
                    Some(self.nodes.len() - 1)
                }
                // The system's own menus (macOS's Services) have no place here.
                MenuItem::SystemMenu(_) => None,
            };
            if let Some(child) = child {
                self.nodes[index].children.push(child);
            }
        }
        index
    }

    /// The tree's revision: the desktop asks again when it changes.
    pub fn revision(&self) -> u32 {
        self.revision
    }

    fn node(&self, id: i32) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// The item `id` and its children down `depth` levels (`-1`: all), or `None` for an id not in the tree.
    pub fn layout(&self, id: i32, depth: i32) -> Option<DbusMenuLayout> {
        let node = self.node(id)?;
        Some(self.layout_of(node, depth))
    }

    fn layout_of(&self, node: &Node, depth: i32) -> DbusMenuLayout {
        let children = if depth == 0 {
            Vec::new()
        } else {
            node.children
                .iter()
                .filter_map(|&i| self.nodes.get(i))
                .map(|child| self.layout_of(child, depth.saturating_sub(1).max(-1)))
                .collect()
        };
        DbusMenuLayout {
            id: node.id,
            props: node.props.clone(),
            children,
        }
    }

    /// What item `id` shows, if it's in the tree.
    pub fn props(&self, id: i32) -> Option<&DbusMenuProps> {
        self.node(id).map(|n| &n.props)
    }

    /// The action to run for a click on item `id`: `None` for a menu, a separator, a disabled item, or an id no longer
    /// in the tree.
    pub fn action(&self, id: i32) -> Option<Box<dyn Action>> {
        self.node(id)
            .filter(|n| n.props.enabled)
            .and_then(|n| n.action.as_ref())
            .map(|a| a.boxed_clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NoAction;

    actions!(dbusmenu_test, [Quit, Open]);

    fn menus(checked: bool) -> Vec<Menu> {
        vec![
            Menu::new("File").items([
                MenuItem::action("Open_File…", Open),
                MenuItem::separator(),
                MenuItem::action("Quit", Quit),
            ]),
            Menu::new("Playback").items([MenuItem::submenu(Menu::new("Program").items([
                MenuItem::action("Program 1", NoAction).checked(checked),
                MenuItem::action("Program 2", NoAction).checked(!checked),
            ]))]),
        ]
    }

    fn shortcut(action: &dyn Action) -> Vec<Vec<String>> {
        if action.partial_eq(&Quit) {
            vec![vec!["Control".into(), "q".into()]]
        } else {
            Vec::new()
        }
    }

    #[test]
    fn the_menus_become_a_tree_the_desktop_can_show() {
        let tree = DbusMenuTree::new(&menus(true), 7, &shortcut);
        assert_eq!(tree.revision(), 7);
        let root = tree.layout(0, -1).expect("the root");
        let names: Vec<_> = root
            .children
            .iter()
            .map(|c| c.props.label.clone())
            .collect();
        assert_eq!(
            names,
            [Some("File".to_owned()), Some("Playback".to_owned())]
        );
        let file = &root.children[0];
        assert!(file.props.submenu);
        assert_eq!(
            file.children[0].props.label.as_deref(),
            Some("Open__File…"),
            "an underscore doubled"
        );
        assert!(file.children[1].props.separator);
        assert_eq!(
            file.children[2].props.shortcut,
            [vec!["Control".to_owned(), "q".to_owned()]]
        );
        let program = &root.children[1].children[0];
        assert_eq!(program.children[0].props.checked, Some(true));
        assert_eq!(program.children[1].props.checked, None);
        // Depth 1: the menus without their items.
        assert!(
            tree.layout(0, 1)
                .expect("root")
                .children
                .iter()
                .all(|c| c.children.is_empty())
        );
    }

    #[test]
    fn a_click_runs_its_item_and_ids_survive_a_rebuild() {
        let before = DbusMenuTree::new(&menus(true), 1, &shortcut);
        let quit = before.layout(0, -1).expect("root").children[0].children[2].id;
        assert!(before.action(quit).is_some_and(|a| a.partial_eq(&Quit)));
        let separator = before.layout(0, -1).expect("root").children[0].children[1].id;
        assert!(before.action(separator).is_none());
        assert!(before.action(0).is_none(), "the root runs nothing");
        assert!(
            before.action(12_345).is_none(),
            "an id not in the tree does nothing"
        );
        // The menus rebuilt (a check moved): the same item keeps its id.
        let after = DbusMenuTree::new(&menus(false), 2, &shortcut);
        assert!(after.action(quit).is_some_and(|a| a.partial_eq(&Quit)));
        let p2 = |t: &DbusMenuTree| {
            t.layout(0, -1).expect("root").children[1].children[0].children[1].id
        };
        assert_eq!(p2(&before), p2(&after));
        assert_eq!(after.props(p2(&after)).and_then(|p| p.checked), Some(true));
    }

    #[test]
    fn a_disabled_item_runs_nothing() {
        let menus = vec![Menu::new("File").items([MenuItem::action("Quit", Quit).disabled(true)])];
        let tree = DbusMenuTree::new(&menus, 1, &shortcut);
        let quit = tree.layout(0, -1).expect("root").children[0].children[0].id;
        assert!(!tree.props(quit).expect("listed").enabled);
        assert!(tree.action(quit).is_none());
    }
}
