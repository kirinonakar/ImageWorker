use anyhow::Result;
use imageworker::film;

#[test]
fn film_weights_follow_the_selected_root() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("models");
    let nested = root.join("video/weights/film_net_fp32.pt");
    std::fs::create_dir_all(nested.parent().unwrap())?;
    std::fs::write(dir.path().join("film_net_fp32.pt"), [])?;
    assert!(film::find_weights(&root).is_err());
    std::fs::write(&nested, [])?;
    assert_eq!(film::find_weights(&root)?, nested);
    let preferred = root.join("etcs/film_net_fp32.pt");
    std::fs::create_dir_all(preferred.parent().unwrap())?;
    std::fs::write(&preferred, [])?;
    assert_eq!(film::find_weights(&root)?, preferred);
    Ok(())
}
