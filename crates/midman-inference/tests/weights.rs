// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "tests/weights.rs"
// ============================================================================
//! Loading weights from checkpoints and training state files.

mod common;

use common::{bits, config, model, tokens, weights_file};
use midman_checkpoint::TensorFile;
use midman_inference::{Engine, Weights};
use midman_model_config::{ModelConfig, Preset};
use midman_nn::Module;
use midman_optim::AdamW;
use midman_training::{state_to_file, Progress, TrainConfig};
use std::collections::BTreeMap;

/// A tensor's shape and values after a change.
type Edit = (Vec<usize>, Vec<f32>);

/// How a test changes a tensor given its name, shape and values.
type Change<'a> = &'a dyn Fn(&str, &[usize], &[f32]) -> Edit;

/// The same file with some tensors left out, some changed and some added.
fn rebuilt(
    file: &TensorFile,
    keep: &dyn Fn(&str) -> bool,
    change: Change<'_>,
    extra: &[(&str, Vec<usize>, Vec<f32>)],
) -> TensorFile {
    let mut out = TensorFile::new();
    for (k, v) in file.metadata() {
        out.set_metadata(k.clone(), v.clone());
    }
    for t in file.tensors() {
        if keep(t.name()) {
            let (shape, data) = change(t.name(), t.shape(), t.data());
            out.push(t.name(), &shape, &data).unwrap();
        }
    }
    for (name, shape, data) in extra {
        out.push(*name, shape, data).unwrap();
    }
    out
}

fn unchanged(_: &str, shape: &[usize], data: &[f32]) -> Edit {
    (shape.to_vec(), data.to_vec())
}

/// A training state file of the model, written by `midman-training` itself.
fn state_file(model: &midman_model::MidManModel) -> TensorFile {
    let optimizer = AdamW::new(0.9, 0.95, 1e-8, 0.1).unwrap();
    let progress = Progress { step: 0, epoch: 0, position: 0 };
    let train = TrainConfig::new(2, 8, 10);
    state_to_file(&model.parameters(), &optimizer, progress, &train, &BTreeMap::new()).unwrap()
}

fn first_logits(engine: &Engine, ids: &[u32]) -> Vec<u32> {
    bits(&engine.forward(&mut engine.new_cache(), ids).unwrap())
}

#[test]
fn a_checkpoint_loads_and_every_value_is_counted() {
    for (n_heads, n_kv_heads, tied) in [(4, 2, true), (4, 4, false)] {
        let cfg = config(n_heads, n_kv_heads, tied);
        let m = model(&cfg, 0.3, 1);
        let weights = Weights::from_file(&weights_file(&m), &cfg).unwrap();
        assert_eq!(weights.num_parameters() as u64, cfg.param_count().unwrap());
        assert_eq!(weights.num_parameters(), m.num_parameters());
        assert_eq!(weights.config(), &cfg);
    }
}

#[test]
fn a_training_state_file_loads_to_the_same_engine_as_the_checkpoint() {
    let cfg = config(4, 2, false);
    let m = model(&cfg, 0.3, 2);
    let from_checkpoint =
        Engine::new(Weights::from_file(&weights_file(&m), &cfg).unwrap()).unwrap();
    let from_state = Engine::new(Weights::from_file(&state_file(&m), &cfg).unwrap()).unwrap();
    let ids = tokens(9, cfg.vocab_size, 1);
    assert_eq!(first_logits(&from_state, &ids), first_logits(&from_checkpoint, &ids));
}

#[test]
fn the_optimizer_moments_in_a_state_file_are_left_unread() {
    let cfg = config(4, 2, true);
    let m = model(&cfg, 0.3, 3);
    let state = state_file(&m);
    let moments = [
        (
            "adamw.m/embed_tokens.weight",
            vec![cfg.vocab_size, cfg.d_model],
            vec![0.5; cfg.vocab_size * cfg.d_model],
        ),
        ("adamw.v/final_norm.weight", vec![cfg.d_model], vec![0.25; cfg.d_model]),
    ];
    let with_moments = rebuilt(&state, &|_| true, &unchanged, &moments);
    assert!(Weights::from_file(&with_moments, &cfg).is_ok());
    // But a stray parameter is an error even in a state file.
    let stray = rebuilt(&state, &|_| true, &unchanged, &[("param/extra", vec![1], vec![0.0])]);
    let err = Weights::from_file(&stray, &cfg).unwrap_err().to_string();
    assert!(err.contains("param/extra"), "{err}");
}

#[test]
fn a_missing_tensor_is_named() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 4));
    let cut = rebuilt(&file, &|n| n != "blocks.1.mlp.up_proj.weight", &unchanged, &[]);
    let err = Weights::from_file(&cut, &cfg).unwrap_err().to_string();
    assert!(err.contains("lacks 1") && err.contains("blocks.1.mlp.up_proj.weight"), "{err}");
    // Many missing: five names and a count.
    let bare = rebuilt(&file, &|n| n == "embed_tokens.weight", &unchanged, &[]);
    let err = Weights::from_file(&bare, &cfg).unwrap_err().to_string();
    // A tied model of two layers has 1 + 2 * 9 + 1 = 20 tensors; 19 are missing.
    assert!(err.contains("lacks 19") && err.contains("and 14 more"), "{err}");
}

#[test]
fn the_list_of_names_stops_at_five_and_counts_the_rest() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 4));
    let names: Vec<String> = file.tensors().iter().map(|t| t.name().to_string()).collect();
    for (missing, expect_more) in [(5, None), (6, Some("and 1 more")), (7, Some("and 2 more"))] {
        let drop: Vec<&String> = names.iter().rev().take(missing).collect();
        let cut = rebuilt(&file, &|n| !drop.iter().any(|d| d.as_str() == n), &unchanged, &[]);
        let err = Weights::from_file(&cut, &cfg).unwrap_err().to_string();
        assert!(err.contains(&format!("lacks {missing}")), "{err}");
        match expect_more {
            None => assert!(!err.contains("more"), "{err}"),
            Some(text) => assert!(err.contains(text), "{err}"),
        }
        let listed = drop.iter().filter(|d| err.contains(d.as_str())).count();
        assert_eq!(listed, missing.min(5), "{err}");
    }
}

#[test]
fn an_extra_tensor_is_named() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 5));
    let more = rebuilt(
        &file,
        &|_| true,
        &unchanged,
        &[(
            "lm_head.weight",
            vec![cfg.d_model, cfg.vocab_size],
            vec![0.0; cfg.d_model * cfg.vocab_size],
        )],
    );
    let err = Weights::from_file(&more, &cfg).unwrap_err().to_string();
    assert!(err.contains("does not") && err.contains("lm_head.weight"), "{err}");
}

#[test]
fn a_tensor_of_another_shape_is_named_with_both_shapes() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 6));
    let wrong = rebuilt(
        &file,
        &|_| true,
        &|name, shape, data| {
            if name == "blocks.0.attn.k_proj.weight" {
                (vec![shape[1], shape[0]], data.to_vec()) // transposed: the layout mistake to catch
            } else {
                (shape.to_vec(), data.to_vec())
            }
        },
        &[],
    );
    let err = Weights::from_file(&wrong, &cfg).unwrap_err().to_string();
    assert!(
        err.contains("blocks.0.attn.k_proj.weight")
            && err.contains("[8, 16]")
            && err.contains("[16, 8]"),
        "{err}"
    );
}

#[test]
fn the_wrong_config_is_refused() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 7));
    for other in [
        ModelConfig { d_model: 32, ..cfg.clone() },
        ModelConfig { n_layers: 3, ..cfg.clone() },
        ModelConfig { n_kv_heads: 1, ..cfg.clone() },
        ModelConfig { d_ff: 32, ..cfg.clone() },
        ModelConfig { vocab_size: 21, ..cfg.clone() },
        ModelConfig { tie_embeddings: false, ..cfg.clone() },
    ] {
        assert!(Weights::from_file(&file, &other).is_err(), "{other:?}");
    }
    // An invalid config fails before the file is looked at.
    let invalid = ModelConfig { n_heads: 3, ..cfg };
    assert!(Weights::from_file(&file, &invalid).is_err());
}

#[test]
fn a_value_that_is_not_finite_is_refused_by_tensor_name() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 8));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let broken = rebuilt(
            &file,
            &|_| true,
            &|name, shape, data| {
                let mut data = data.to_vec();
                if name == "final_norm.weight" {
                    data[3] = bad;
                }
                (shape.to_vec(), data)
            },
            &[],
        );
        let err = Weights::from_file(&broken, &cfg).unwrap_err().to_string();
        assert!(
            err.contains("final_norm.weight")
                && err.contains("not finite")
                && err.contains("element 3"),
            "{err}"
        );
    }
}

#[test]
fn a_file_of_another_kind_or_version_is_refused() {
    let cfg = config(4, 2, true);
    let file = weights_file(&model(&cfg, 0.3, 9));

    let mut no_format = TensorFile::new();
    for t in file.tensors() {
        no_format.push(t.name(), t.shape(), t.data()).unwrap();
    }
    let err = Weights::from_file(&no_format, &cfg).unwrap_err().to_string();
    assert!(err.contains("neither"), "{err}");
    assert!(Weights::vocab_size_of(&no_format).is_err());

    let mut newer = rebuilt(&file, &|_| true, &unchanged, &[]);
    newer.set_metadata("checkpoint_version", "2");
    assert!(Weights::from_file(&newer, &cfg).is_err());

    let mut state = state_file(&model(&cfg, 0.3, 9));
    state.set_metadata("state_version", "2");
    let err = Weights::from_file(&state, &cfg).unwrap_err().to_string();
    assert!(err.contains("state_version"), "{err}");
}

#[test]
fn the_vocabulary_is_read_from_the_embedding_table() {
    let cfg = config(4, 2, true);
    let m = model(&cfg, 0.3, 10);
    assert_eq!(Weights::vocab_size_of(&weights_file(&m)).unwrap(), cfg.vocab_size);
    assert_eq!(Weights::vocab_size_of(&state_file(&m)).unwrap(), cfg.vocab_size);
    let no_embedding = rebuilt(&weights_file(&m), &|n| n != "embed_tokens.weight", &unchanged, &[]);
    assert!(Weights::vocab_size_of(&no_embedding).is_err());
    let flat = rebuilt(
        &weights_file(&m),
        &|_| true,
        &|n, s, d| {
            if n == "embed_tokens.weight" {
                (vec![s[0] * s[1]], d.to_vec())
            } else {
                (s.to_vec(), d.to_vec())
            }
        },
        &[],
    );
    assert!(Weights::vocab_size_of(&flat).is_err());
}

#[test]
fn a_preset_model_is_recognised_and_a_custom_one_is_not() {
    for preset in [Preset::Smoke, Preset::Tiny, Preset::Mini] {
        let m = model(&preset.default_config(), 0.02, 11);
        assert_eq!(Weights::presets_matching(&weights_file(&m)).unwrap(), vec![preset], "{preset}");
        assert_eq!(
            Weights::presets_matching(&state_file(&m)).unwrap(),
            vec![preset],
            "{preset} state"
        );
    }
    // The same preset at another vocabulary size is still that preset.
    let other_vocab = model(&Preset::Smoke.config(300), 0.02, 12);
    assert_eq!(
        Weights::presets_matching(&weights_file(&other_vocab)).unwrap(),
        vec![Preset::Smoke]
    );
    // A model that is no preset matches none.
    let custom = model(&config(4, 2, true), 0.3, 13);
    assert!(Weights::presets_matching(&weights_file(&custom)).unwrap().is_empty());
    // A preset file with a tensor missing or added matches none.
    let smoke = weights_file(&model(&Preset::Smoke.default_config(), 0.02, 14));
    let cut = rebuilt(&smoke, &|n| n != "final_norm.weight", &unchanged, &[]);
    assert!(Weights::presets_matching(&cut).unwrap().is_empty());
    let added = rebuilt(&smoke, &|_| true, &unchanged, &[("zzz", vec![1], vec![0.0])]);
    assert!(Weights::presets_matching(&added).unwrap().is_empty());
}
