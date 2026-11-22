// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "quant_report.rs"
// ============================================================================
//! What the `quant_eval` example needs besides the quantizer: finding the preset of a weights
//! file and writing the table of results.

use midman_checkpoint::TensorFile;
use midman_foundation::{Error, Result};
use midman_model_config::Preset;
use std::fmt::Write as _;

/// The preset a weights file was made with, and its vocabulary, read from the shapes of the
/// tensors: the vocabulary and the width from `embed_tokens.weight`, the number of blocks from
/// `blocks.{i}.attn_norm.weight`, the feed-forward width from `blocks.0.mlp.up_proj.weight`
/// (stored `[width, feed-forward]`).
///
/// # Errors
///
/// Returns an error naming what was found if the file has no embedding or no block, or if no
/// preset has those sizes.
pub fn detect_preset(file: &TensorFile) -> Result<(Preset, usize)> {
    let embed = file.get("embed_tokens.weight").ok_or_else(|| {
        Error::invalid("the file has no `embed_tokens.weight`: it is not a weights file")
    })?;
    let [vocab, width] = embed.shape() else {
        return Err(Error::invalid(format!(
            "`embed_tokens.weight` has shape {:?}, not [vocab, width]",
            embed.shape()
        )));
    };
    let (vocab, width) = (*vocab, *width);
    let layers =
        (0..).take_while(|i| file.get(&format!("blocks.{i}.attn_norm.weight")).is_some()).count();
    let ff = match file.get("blocks.0.mlp.up_proj.weight").map(|t| t.shape().to_vec()) {
        Some(shape) if shape.len() == 2 => shape[1],
        _ => return Err(Error::invalid("the file has no matrix `blocks.0.mlp.up_proj.weight`")),
    };
    Preset::ALL
        .iter()
        .copied()
        .find(|p| {
            let c = p.config(vocab);
            c.d_model == width && c.n_layers == layers && c.d_ff == ff
        })
        .map(|p| (p, vocab))
        .ok_or_else(|| {
            Error::invalid(format!(
                "no preset has width {width}, {layers} blocks and feed-forward width {ff} (vocabulary {vocab})"
            ))
        })
}

/// A list of widths such as `8,4,3,2`.
///
/// # Errors
///
/// Returns an error for an empty list or a part that is not a number from 1 to 8.
pub fn parse_bits(text: &str) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for part in text.split(',') {
        let bits: u32 = part
            .trim()
            .parse()
            .map_err(|_| Error::invalid(format!("`{part}` is not a number of bits")))?;
        if !(1..=8).contains(&bits) {
            return Err(Error::invalid(format!("{bits} bits is not from 1 to 8")));
        }
        out.push(bits);
    }
    Ok(out)
}

/// One configuration's results.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The name of the configuration (`f32`, `tq4`, ...).
    pub config: String,
    /// Bits a weight takes over the whole file.
    pub bits_per_weight: f64,
    /// The squared error over the squared size of the weights that were quantized.
    pub weight_error: f64,
    /// The held-out loss on each set, in the order of the sets.
    pub losses: Vec<f32>,
}

impl Row {
    /// The mean of the losses over the sets, each set counting the same.
    pub fn mean_loss(&self) -> f32 {
        if self.losses.is_empty() {
            return 0.0;
        }
        self.losses.iter().sum::<f32>() / self.losses.len() as f32
    }
}

/// The table as tab-separated text: `config`, `bits_per_weight`, `weight_error`, a column for
/// each set, and `mean`.
pub fn render_tsv(sets: &[String], rows: &[Row]) -> String {
    let mut out = String::from("config\tbits_per_weight\tweight_error");
    for set in sets {
        let _ = write!(out, "\t{set}");
    }
    out.push_str("\tmean\n");
    for row in rows {
        let _ = write!(out, "{}\t{:.3}\t{:.5}", row.config, row.bits_per_weight, row.weight_error);
        for loss in &row.losses {
            let _ = write!(out, "\t{loss:.4}");
        }
        let _ = writeln!(out, "\t{:.4}", row.mean_loss());
    }
    out
}

/// The table as Markdown, with the change from the first row (the f32 model) after each loss.
pub fn render_markdown(sets: &[String], rows: &[Row]) -> String {
    let mut out = String::from("| config | bits/weight | weight error |");
    for set in sets {
        let _ = write!(out, " {set} | change |");
    }
    out.push_str(" mean | change |\n|---|---|---|");
    for _ in 0..=sets.len() {
        out.push_str("---|---|");
    }
    out.push('\n');
    let base = rows.first();
    for row in rows {
        let _ = write!(
            out,
            "| `{}` | {:.2} | {:.5} |",
            row.config, row.bits_per_weight, row.weight_error
        );
        for (k, loss) in row.losses.iter().enumerate() {
            let delta = loss - base.map_or(*loss, |b| b.losses[k]);
            let _ = write!(out, " {loss:.4} | {delta:+.4} |");
        }
        let delta = row.mean_loss() - base.map_or(row.mean_loss(), Row::mean_loss);
        let _ = writeln!(out, " {:.4} | {delta:+.4} |", row.mean_loss());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_checkpoint::parameters_to_file;
    use midman_foundation::Rng;
    use midman_model::MidManModel;
    use midman_nn::Module;
    use std::collections::BTreeMap;

    fn file_of(preset: Preset, vocab: usize) -> TensorFile {
        let mut rng = Rng::seed_from_u64(1);
        let model = MidManModel::new(&preset.config(vocab), &mut rng).unwrap();
        let params = model.parameters();
        parameters_to_file(&params, &BTreeMap::new()).unwrap()
    }

    #[test]
    fn the_preset_is_found_from_the_shapes() {
        for (preset, vocab) in
            [(Preset::Smoke, 256), (Preset::Tiny, 4096), (Preset::Mini, 4096), (Preset::Tiny, 300)]
        {
            assert_eq!(
                detect_preset(&file_of(preset, vocab)).unwrap(),
                (preset, vocab),
                "{preset:?} {vocab}"
            );
        }
    }

    #[test]
    fn a_file_that_is_not_a_weights_file_or_matches_no_preset_is_refused_with_what_was_found() {
        let empty = TensorFile::new();
        assert!(detect_preset(&empty)
            .unwrap_err()
            .to_string()
            .contains("no `embed_tokens.weight`"));
        let mut vector = TensorFile::new();
        vector.push("embed_tokens.weight", &[10], &[0.0; 10]).unwrap();
        assert!(detect_preset(&vector).unwrap_err().to_string().contains("not [vocab, width]"));
        let mut odd = TensorFile::new();
        odd.push("embed_tokens.weight", &[10, 24], &[0.0; 240]).unwrap();
        assert!(detect_preset(&odd)
            .unwrap_err()
            .to_string()
            .contains("no matrix `blocks.0.mlp.up_proj.weight`"));
        odd.push("blocks.0.attn_norm.weight", &[24], &[0.0; 24]).unwrap();
        odd.push("blocks.0.mlp.up_proj.weight", &[24, 40], &[0.0; 960]).unwrap();
        let err = detect_preset(&odd).unwrap_err().to_string();
        assert!(
            err.contains("width 24, 1 blocks and feed-forward width 40 (vocabulary 10)"),
            "{err}"
        );
    }

    #[test]
    fn widths_are_a_comma_separated_list_of_numbers_from_1_to_8() {
        assert_eq!(parse_bits("8,4,3,2").unwrap(), [8, 4, 3, 2]);
        assert_eq!(parse_bits(" 4 ").unwrap(), [4]);
        for bad in ["", "0", "9", "4,x", "4,,3", "-1"] {
            assert!(parse_bits(bad).is_err(), "{bad:?}");
        }
    }

    fn rows() -> Vec<Row> {
        vec![
            Row {
                config: "f32".into(),
                bits_per_weight: 32.0,
                weight_error: 0.0,
                losses: vec![3.5, 4.5],
            },
            Row {
                config: "tq4".into(),
                bits_per_weight: 4.5625,
                weight_error: 0.0095,
                losses: vec![3.75, 4.5],
            },
        ]
    }

    #[test]
    fn the_tsv_has_a_column_for_each_set_and_the_mean() {
        let sets = vec!["rust-code".to_string(), "shell-code".to_string()];
        assert_eq!(
            render_tsv(&sets, &rows()),
            "config\tbits_per_weight\tweight_error\trust-code\tshell-code\tmean\nf32\t32.000\t0.00000\t3.5000\t4.5000\t4.0000\ntq4\t4.562\t0.00950\t3.7500\t4.5000\t4.1250\n"
        );
    }

    #[test]
    fn the_markdown_shows_the_change_from_the_first_row() {
        let sets = vec!["rust-code".to_string(), "shell-code".to_string()];
        let md = render_markdown(&sets, &rows());
        assert_eq!(
            md,
            "| config | bits/weight | weight error | rust-code | change | shell-code | change | mean | change |\n|---|---|---|---|---|---|---|---|---|\n| `f32` | 32.00 | 0.00000 | 3.5000 | +0.0000 | 4.5000 | +0.0000 | 4.0000 | +0.0000 |\n| `tq4` | 4.56 | 0.00950 | 3.7500 | +0.2500 | 4.5000 | +0.0000 | 4.1250 | +0.1250 |\n"
        );
        assert_eq!(render_markdown(&[], &[]).lines().count(), 2);
        assert_eq!(
            Row { config: String::new(), bits_per_weight: 0.0, weight_error: 0.0, losses: vec![] }
                .mean_loss(),
            0.0
        );
    }
}
