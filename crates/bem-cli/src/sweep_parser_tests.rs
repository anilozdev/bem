use super::*;

fn owned(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn names(parsed: &SweepArgs) -> Vec<&'static str> {
    parsed.descs.iter().map(|d| d.name).collect()
}

#[test]
fn defaults_to_tanh_full_stride() {
    let p = parse_sweep_args(owned(&[]).into_iter()).expect("defaults");
    assert_eq!(names(&p), vec!["tanh"]);
    assert_eq!(p.stride, 1);
    assert_eq!(p.sample_limit, 16);
    assert!(p.threads >= 1);
}

#[test]
fn flag_form_and_all_expansion() {
    let p = parse_sweep_args(
        owned(&[
            "--fn",
            "exp",
            "--threads",
            "8",
            "--stride",
            "65537",
            "--sample-limit",
            "4",
        ])
        .into_iter(),
    )
    .expect("flags");
    assert_eq!(names(&p), vec!["exp"]);
    assert_eq!(p.threads, 8);
    assert_eq!(p.stride, 65537);
    assert_eq!(p.sample_limit, 4);
    let all = parse_sweep_args(owned(&["--fn", "all"]).into_iter()).expect("all");
    assert_eq!(
        names(&all),
        vec![
            "tanh",
            "exp",
            "ln",
            "sin",
            "erf",
            "log1p",
            "sigmoid",
            "log_sigmoid",
            "softplus",
            "silu",
            "gelu",
        ]
    );
}

#[test]
fn legacy_positional_form() {
    let p = parse_sweep_args(owned(&["tanh_f32", "32"]).into_iter()).expect("legacy");
    assert_eq!(names(&p), vec!["tanh"]);
    assert_eq!(p.threads, 32);
    let bare = parse_sweep_args(owned(&["sin"]).into_iter()).expect("bare");
    assert_eq!(names(&bare), vec!["sin"]);
    // --fn wins when combined with a legacy thread count.
    let mixed = parse_sweep_args(owned(&["--fn", "erf", "3"]).into_iter()).expect("mixed");
    assert_eq!(names(&mixed), vec!["erf"]);
    assert_eq!(mixed.threads, 3);
}

#[test]
fn rejects_bad_values() {
    assert!(parse_sweep_args(owned(&["--fn"]).into_iter()).is_err());
    assert!(parse_sweep_args(owned(&["--fn", "log"]).into_iter()).is_err());
    assert!(parse_sweep_args(owned(&["--stride", "0"]).into_iter()).is_err());
    assert!(parse_sweep_args(owned(&["--stride", "x"]).into_iter()).is_err());
    assert!(parse_sweep_args(owned(&["--bogus"]).into_iter()).is_err());
    assert!(parse_sweep_args(owned(&["bogusfn"]).into_iter()).is_err());
}

#[test]
fn compare_legacy_flag() {
    let p =
        parse_sweep_args(owned(&["--fn", "exp", "--compare-legacy"]).into_iter()).expect("compare");
    assert!(p.compare_legacy);
    assert_eq!(names(&p), vec!["exp"]);
    assert!(parse_sweep_args(owned(&["--fn", "tanh", "--compare-legacy"]).into_iter()).is_err());
}
