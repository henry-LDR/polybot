//! `polybot_core`: polybot's game-side work in Rust. Python keeps only the networks and their training.

pub mod effects;
pub mod extras;
pub mod search;
pub mod maps;
pub mod pool;
pub mod replay;
pub mod stats;
pub mod view;

use pyo3::prelude::*;

#[pymodule]
fn polybot_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pool::Pool>()?;
    m.add_class::<replay::Stream>()?;
    m.add_class::<maps::Maps>()?;
    m.add_class::<search::Lines>()?;
    m.add("RULES", view::RULES)?;
    m.add("TILE_PLANES", view::TILE_PLANES)?;
    m.add("RESIGN", view::RESIGN)?;
    m.add("SCORE_PARTS", stats::SCORE_PARTS.to_vec())?;
    m.add("CHECKPOINTS", stats::CHECKPOINTS.to_vec())?;
    m.add("EXTRA_GLOBALS", extras::EXTRA_GLOBALS)?;
    m.add("EXTRA_PLANES", extras::EXTRA_PLANES)?;
    m.add("LABEL_GLOBALS", extras::LABEL_GLOBALS)?;
    m.add("LABEL_PLANES", extras::LABEL_PLANES)?;
    m.add("FUTURE", extras::FUTURE)?;
    m.add("EFFECTS", effects::EFFECTS)?;
    for (name, v) in [
        ("LIVE", search::LIVE),
        ("ENDED", search::ENDED),
        ("REVEAL", search::REVEAL),
        ("CAP", search::CAP),
        ("WON", search::WON),
        ("LOST", search::LOST),
        ("FAILED", search::FAILED),
    ] {
        m.add(format!("LINE_{name}").as_str(), v)?;
    }
    m.add_function(wrap_pyfunction!(tech_width, m)?)?;
    Ok(())
}

/// How many tech slots a view has.
#[pyfunction]
fn tech_width() -> usize {
    view::tech_width()
}
