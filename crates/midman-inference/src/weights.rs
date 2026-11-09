// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "weights.rs"
// ============================================================================
//! The weights of a model, read from a checkpoint into plain vectors.

use midman_checkpoint::{check_header, TensorFile, FORMAT_NAME};
use midman_foundation::{Error, Result};
use midman_model_config::{ModelConfig, Preset};
use std::path::Path;

/// The `format` entry of a training state file (`midman-training`).
const STATE_FORMAT: &str = "midman-training-state";
/// The `state_version` entry the reader accepts.
const STATE_VERSION: &str = "1";
/// Where a state file keeps a parameter: `param/<name>`.
const STATE_PREFIX: &str = "param/";
/// Where a state file keeps the optimizer's moments, which inference does not need.
const MOMENT_PREFIXES: [&str; 2] = ["adamw.m/", "adamw.v/"];
/// How many names an error message lists before it says "and N more".
const NAMES_SHOWN: usize = 5;

/// The weights of one decoder block.
#[derive(Debug, Clone)]
pub(crate) struct LayerWeights {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) o: Vec<f32>,
    pub(crate) mlp_norm: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) down: Vec<f32>,
}

/// Every weight of a model as plain `f32` vectors in the layouts `midman-nn` uses: linear
/// weights are `[in, out]`, the embedding is `[vocab, d_model]`.
#[derive(Debug, Clone)]
pub struct Weights {
    pub(crate) config: ModelConfig,
    pub(crate) embed: Vec<f32>,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) lm_head: Option<Vec<f32>>,
}

/// Where the model's tensors are in a file, and what to skip.
struct Layout {
    prefix: &'static str,
    skip_moments: bool,
}

/// Works out whether `file` is a weights checkpoint or a training state file.
fn layout_of(file: &TensorFile) -> Result<Layout> {
    match file.metadata().get("format").map(String::as_str) {
        Some(FORMAT_NAME) => {
            check_header(file)?;
            Ok(Layout { prefix: "", skip_moments: false })
        }
        Some(STATE_FORMAT) => match file.metadata().get("state_version").map(String::as_str) {
            Some(STATE_VERSION) => Ok(Layout { prefix: STATE_PREFIX, skip_moments: true }),
            other => Err(Error::invalid(format!(
                "the training state has state_version {other:?}; only {STATE_VERSION:?} is read"
            ))),
        },
        other => Err(Error::invalid(format!(
            "the file is neither a {FORMAT_NAME} checkpoint nor a {STATE_FORMAT} file \
             (its format entry is {other:?})"
        ))),
    }
}

/// Every parameter name of a model of this config with its shape, in the order the model
/// declares them (see `docs/midman-model.md`).
fn expected(config: &ModelConfig) -> Vec<(String, Vec<usize>)> {
    let d = config.d_model;
    let kv = config.kv_dim();
    let mut all = vec![("embed_tokens.weight".to_string(), vec![config.vocab_size, d])];
    for i in 0..config.n_layers {
        let b = format!("blocks.{i}");
        all.push((format!("{b}.attn_norm.weight"), vec![d]));
        all.push((format!("{b}.attn.q_proj.weight"), vec![d, d]));
        all.push((format!("{b}.attn.k_proj.weight"), vec![d, kv]));
        all.push((format!("{b}.attn.v_proj.weight"), vec![d, kv]));
        all.push((format!("{b}.attn.o_proj.weight"), vec![d, d]));
        all.push((format!("{b}.mlp_norm.weight"), vec![d]));
        all.push((format!("{b}.mlp.gate_proj.weight"), vec![d, config.d_ff]));
        all.push((format!("{b}.mlp.up_proj.weight"), vec![d, config.d_ff]));
        all.push((format!("{b}.mlp.down_proj.weight"), vec![config.d_ff, d]));
    }
    all.push(("final_norm.weight".to_string(), vec![d]));
    if !config.tie_embeddings {
        all.push(("lm_head.weight".to_string(), vec![d, config.vocab_size]));
    }
    all
}

/// Up to [`NAMES_SHOWN`] names, then a count of the rest.
fn name_list(names: &[String]) -> String {
    let shown = names.iter().take(NAMES_SHOWN).cloned().collect::<Vec<_>>().join(", ");
    match names.len().checked_sub(NAMES_SHOWN) {
        Some(more) if more > 0 => format!("{shown} and {more} more"),
        _ => shown,
    }
}

impl Weights {
    /// Reads the weights of a model of shape `config` from `file`, a weights checkpoint
    /// (`weights.safetensors` of a training run) or a training state file
    /// (`state.safetensors`; the optimizer's moments are left unread).
    ///
    /// Loading is strict, as in `midman-checkpoint`: every parameter must be there with the
    /// shape `config` implies, nothing else may be there, and every value must be finite.
    ///
    /// # Errors
    ///
    /// Returns an error if the config is invalid, the file is neither kind, a tensor is
    /// missing, unexpected or of another shape, or a value is NaN or infinite. The message
    /// names the tensors (up to five, then a count).
    pub fn from_file(file: &TensorFile, config: &ModelConfig) -> Result<Weights> {
        config.validate()?;
        let layout = layout_of(file)?;
        let wanted = expected(config);

        let mut missing = Vec::new();
        let mut wrong = Vec::new();
        for (name, shape) in &wanted {
            match file.get(&format!("{}{name}", layout.prefix)) {
                None => missing.push(name.clone()),
                Some(t) if t.shape() != shape.as_slice() => {
                    wrong.push(format!("{name} is {:?}, not {shape:?}", t.shape()));
                }
                Some(_) => {}
            }
        }
        let unexpected: Vec<String> = file
            .tensors()
            .iter()
            .map(|t| t.name())
            .filter(|name| {
                !(layout.skip_moments && MOMENT_PREFIXES.iter().any(|p| name.starts_with(p)))
            })
            .filter(|name| {
                !name
                    .strip_prefix(layout.prefix)
                    .is_some_and(|short| wanted.iter().any(|(n, _)| n == short))
            })
            .map(str::to_string)
            .collect();
        if !missing.is_empty() {
            return Err(Error::invalid(format!(
                "the file lacks {} tensor(s) the model needs: {}",
                missing.len(),
                name_list(&missing)
            )));
        }
        if !wrong.is_empty() {
            return Err(Error::invalid(format!(
                "{} tensor(s) have another shape than the config implies: {}",
                wrong.len(),
                name_list(&wrong)
            )));
        }
        if !unexpected.is_empty() {
            return Err(Error::invalid(format!(
                "the file has {} tensor(s) the model does not: {}",
                unexpected.len(),
                name_list(&unexpected)
            )));
        }

        let take = |name: &str| -> Result<Vec<f32>> {
            let tensor = file
                .get(&format!("{}{name}", layout.prefix))
                .ok_or_else(|| Error::invalid(format!("the file lacks {name}")))?;
            if let Some(at) = tensor.data().iter().position(|v| !v.is_finite()) {
                return Err(Error::invalid(format!(
                    "{name} holds a value that is not finite (element {at})"
                )));
            }
            Ok(tensor.data().to_vec())
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let b = format!("blocks.{i}");
            layers.push(LayerWeights {
                attn_norm: take(&format!("{b}.attn_norm.weight"))?,
                q: take(&format!("{b}.attn.q_proj.weight"))?,
                k: take(&format!("{b}.attn.k_proj.weight"))?,
                v: take(&format!("{b}.attn.v_proj.weight"))?,
                o: take(&format!("{b}.attn.o_proj.weight"))?,
                mlp_norm: take(&format!("{b}.mlp_norm.weight"))?,
                gate: take(&format!("{b}.mlp.gate_proj.weight"))?,
                up: take(&format!("{b}.mlp.up_proj.weight"))?,
                down: take(&format!("{b}.mlp.down_proj.weight"))?,
            });
        }
        Ok(Weights {
            config: config.clone(),
            embed: take("embed_tokens.weight")?,
            layers,
            final_norm: take("final_norm.weight")?,
            lm_head: if config.tie_embeddings { None } else { Some(take("lm_head.weight")?) },
        })
    }

    /// Reads a checkpoint or state file from disk and then [`Weights::from_file`].
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or parsed, or under the conditions of
    /// [`Weights::from_file`].
    pub fn load(path: impl AsRef<Path>, config: &ModelConfig) -> Result<Weights> {
        Weights::from_file(&TensorFile::load(path)?, config)
    }

    /// The vocabulary size a file's embedding table says (its first axis). The config of a
    /// trained model needs it, because the presets leave the vocabulary to the tokenizer.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is neither kind or has no two-axis `embed_tokens.weight`.
    pub fn vocab_size_of(file: &TensorFile) -> Result<usize> {
        let layout = layout_of(file)?;
        let name = format!("{}embed_tokens.weight", layout.prefix);
        match file.get(&name).map(|t| t.shape()) {
            Some(&[vocab, _]) if vocab > 0 => Ok(vocab),
            Some(shape) => {
                Err(Error::invalid(format!("{name} has shape {shape:?}, not [vocab, d_model]")))
            }
            None => Err(Error::invalid(format!("the file has no {name}"))),
        }
    }

    /// The presets whose model has exactly the tensors in `file`, by name and shape.
    /// A file of a preset model gives one; an empty list means a custom shape.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is neither kind or has no readable embedding table.
    pub fn presets_matching(file: &TensorFile) -> Result<Vec<Preset>> {
        let vocab = Weights::vocab_size_of(file)?;
        let layout = layout_of(file)?;
        let mut found = Vec::new();
        for preset in Preset::ALL {
            let config = preset.config(vocab);
            if config.validate().is_err() {
                continue;
            }
            let wanted = expected(&config);
            let mut names = 0;
            let mut all_match = true;
            for tensor in file.tensors() {
                let name = tensor.name();
                if layout.skip_moments && MOMENT_PREFIXES.iter().any(|p| name.starts_with(p)) {
                    continue;
                }
                names += 1;
                let short = name.strip_prefix(layout.prefix).unwrap_or(name);
                match wanted.iter().find(|(n, _)| n == short) {
                    Some((_, shape)) if shape.as_slice() == tensor.shape() => {}
                    _ => {
                        all_match = false;
                        break;
                    }
                }
            }
            if all_match && names == wanted.len() {
                found.push(preset);
            }
        }
        Ok(found)
    }

    /// The configuration these weights were read for.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The total number of values held.
    pub fn num_parameters(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                l.attn_norm.len()
                    + l.q.len()
                    + l.k.len()
                    + l.v.len()
                    + l.o.len()
                    + l.mlp_norm.len()
                    + l.gate.len()
                    + l.up.len()
                    + l.down.len()
            })
            .sum();
        self.embed.len()
            + layers
            + self.final_norm.len()
            + self.lm_head.as_ref().map_or(0, Vec::len)
    }
}
