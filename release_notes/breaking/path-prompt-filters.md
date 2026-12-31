gpui: `PathPromptOptions` has a new `filters` field: the kinds of file a file
dialog offers (`PathFilter`: a name and its extensions), shown as a list on
Windows and Linux, and as the allowed types on macOS. Migrate by adding
`filters: Vec::new()` to keep offering any file.
