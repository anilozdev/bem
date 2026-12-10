//! Header-drift guard: every `extern "C"` symbol exported from the
//! bem-ffi sources (direct functions and macro-generated ones) must
//! be declared in `include/bem.h`.

use std::path::PathBuf;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn exported_symbols() -> Vec<String> {
    let src_dir = manifest_dir().join("src");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&src_dir)
        .expect("read bem-ffi src")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "rs").unwrap_or(false))
        .collect();
    paths.sort();
    let mut symbols = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path).expect("read source file");
        for line in text.lines() {
            if let Some(pos) = line.find("extern \"C\" fn ") {
                let rest = &line[pos + "extern \"C\" fn ".len()..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if name.starts_with("bem_") {
                    symbols.push(name);
                }
            }
            // Macro-generated exports: scalar_f32!(fn_name, bem_symbol);
            for macro_name in ["scalar_f32!(", "scalar_f64!(", "buf_f32!(", "buf_f64!("] {
                if line.contains(macro_name) {
                    if let Some(inner) = line.split(macro_name).nth(1) {
                        if let Some(second) = inner.split(',').nth(1) {
                            symbols.push(
                                second
                                    .trim()
                                    .trim_end_matches([')', ';'])
                                    .trim()
                                    .to_string(),
                            );
                        }
                    }
                }
            }
        }
    }
    symbols.sort();
    symbols.dedup();
    symbols
}

#[test]
fn header_declares_every_exported_symbol() {
    let header = std::fs::read_to_string(manifest_dir().join("include/bem.h"))
        .expect("read bem.h (did the include directory move?)");
    let symbols = exported_symbols();
    assert!(
        symbols.len() >= 40,
        "scanner found only {} exports; parsing is probably broken: {symbols:?}",
        symbols.len()
    );
    for symbol in &symbols {
        assert!(
            header.contains(symbol.as_str()),
            "bem.h is missing exported symbol {symbol} (header drift!)"
        );
    }
}

#[test]
fn header_has_guards_and_cpp_compatibility() {
    let header = std::fs::read_to_string(manifest_dir().join("include/bem.h")).expect("read bem.h");
    for needle in [
        "#ifndef BEM_H",
        "#define BEM_H",
        "extern \"C\"",
        "#include <stddef.h>",
        "#include <stdint.h>",
    ] {
        assert!(header.contains(needle), "bem.h missing {needle}");
    }
}
