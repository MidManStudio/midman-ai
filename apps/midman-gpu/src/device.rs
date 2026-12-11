// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "device.rs"
// ============================================================================
//! What a training step needs from a device, and how its kernel calls are checked.
//!
//! The step in `step.rs` is written once, over the [`Device`] trait. One implementation runs the
//! kernels of `ops.rs` on a GPU (`gpu.rs`, with the `cuda` feature); another runs the same
//! source on the CPU (in `tests/step_host.rs`) so the whole step can be compared with the CPU
//! model without a card. Every call names its kernel with [`Kernel`] and gives its arguments as
//! [`Arg`]s, and [`check_args`] compares them with the parameter list that [`parameters`] reads
//! out of the kernel's own source, so a call with an argument in the wrong place or of the wrong
//! size is refused on every device, and not only where it would silently read garbage.

use crate::ops::{self, Launch};
use midman_foundation::{Error, Result};

/// A kernel of `ops::SOURCE`; `Kernel::ALL[i]` is `ops::ENTRIES[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// `matmul`.
    Matmul,
    /// `embed_fwd`.
    EmbedFwd,
    /// `embed_bwd`.
    EmbedBwd,
    /// `rmsnorm_fwd`.
    RmsnormFwd,
    /// `rmsnorm_bwd_dx`.
    RmsnormBwdDx,
    /// `rmsnorm_bwd_dw`.
    RmsnormBwdDw,
    /// `rope_fwd`.
    RopeFwd,
    /// `rope_bwd`.
    RopeBwd,
    /// `attn_fwd`.
    AttnFwd,
    /// `attn_bwd_prep`.
    AttnBwdPrep,
    /// `attn_bwd_dq`.
    AttnBwdDq,
    /// `attn_bwd_dkv`.
    AttnBwdDkv,
    /// `swiglu_fwd`.
    SwigluFwd,
    /// `swiglu_bwd`.
    SwigluBwd,
    /// `add`.
    Add,
    /// `add_inplace`.
    AddInplace,
    /// `copy_f`.
    CopyF,
    /// `zero_f`.
    ZeroF,
    /// `ce_fwd_bwd`.
    CeFwdBwd,
    /// `mean_f`.
    MeanF,
    /// `sumsq`.
    Sumsq,
    /// `clip_factor`.
    ClipFactor,
    /// `adamw`.
    Adamw,
}

impl Kernel {
    /// Every kernel, in the order of `ops::ENTRIES`.
    pub const ALL: [Kernel; 23] = [
        Kernel::Matmul,
        Kernel::EmbedFwd,
        Kernel::EmbedBwd,
        Kernel::RmsnormFwd,
        Kernel::RmsnormBwdDx,
        Kernel::RmsnormBwdDw,
        Kernel::RopeFwd,
        Kernel::RopeBwd,
        Kernel::AttnFwd,
        Kernel::AttnBwdPrep,
        Kernel::AttnBwdDq,
        Kernel::AttnBwdDkv,
        Kernel::SwigluFwd,
        Kernel::SwigluBwd,
        Kernel::Add,
        Kernel::AddInplace,
        Kernel::CopyF,
        Kernel::ZeroF,
        Kernel::CeFwdBwd,
        Kernel::MeanF,
        Kernel::Sumsq,
        Kernel::ClipFactor,
        Kernel::Adamw,
    ];

    /// The name of the kernel in the source.
    pub fn name(self) -> &'static str {
        ops::ENTRIES[self as usize]
    }
}

/// What a kernel parameter is, as far as a launch cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgKind {
    /// A pointer to device memory.
    Buffer,
    /// A 32-bit integer.
    I32,
    /// A 64-bit integer.
    I64,
    /// A 32-bit float.
    F32,
}

/// An argument of a launch: a buffer on the device or a number.
#[derive(Debug)]
pub enum Arg<'a, B> {
    /// A buffer.
    Buffer(&'a B),
    /// A 32-bit integer (`int`).
    I32(i32),
    /// A 64-bit integer (`long long`).
    I64(i64),
    /// A 32-bit float (`float`).
    F32(f32),
}

impl<B> Arg<'_, B> {
    /// The kind of the argument.
    pub fn kind(&self) -> ArgKind {
        match self {
            Arg::Buffer(_) => ArgKind::Buffer,
            Arg::I32(_) => ArgKind::I32,
            Arg::I64(_) => ArgKind::I64,
            Arg::F32(_) => ArgKind::F32,
        }
    }
}

/// One parameter of a kernel, read from its declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    /// The C type as written, for example `const float*`.
    pub ctype: String,
    /// The name in the source.
    pub name: String,
    /// What a launch has to give for it.
    pub kind: ArgKind,
}

/// The parameters of `kernel`, read from the text of its declaration in [`ops::SOURCE`].
///
/// # Errors
///
/// Returns an error if the declaration is missing or has a type a launch cannot give.
pub fn parameters(kernel: Kernel) -> Result<Vec<Param>> {
    let head = format!("extern \"C\" __global__ void {}(", kernel.name());
    let start = ops::SOURCE.find(&head).ok_or_else(|| {
        Error::invalid(format!("the kernel {} is not in the source", kernel.name()))
    })? + head.len();
    let length = ops::SOURCE[start..].find(')').ok_or_else(|| {
        Error::invalid(format!("the kernel {} has no end to its parameters", kernel.name()))
    })?;
    ops::SOURCE[start..start + length].split(',').map(parse_param).collect()
}

fn parse_param(text: &str) -> Result<Param> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let (last, rest) =
        words.split_last().ok_or_else(|| Error::invalid("a kernel parameter is empty"))?;
    let stars = last.chars().take_while(|&c| c == '*').count();
    let name = last.trim_start_matches('*').to_string();
    let mut ctype = rest.join(" ");
    ctype.push_str(&"*".repeat(stars));
    let kind = if ctype.contains('*') {
        ArgKind::Buffer
    } else {
        match ctype.as_str() {
            "int" => ArgKind::I32,
            "long long" => ArgKind::I64,
            "float" => ArgKind::F32,
            other => {
                return Err(Error::invalid(format!(
                    "the parameter type `{other}` cannot be launched"
                )))
            }
        }
    };
    Ok(Param { ctype, name, kind })
}

/// Checks that `args` are what `kernel` takes: as many, and of the same kinds in the same order.
///
/// # Errors
///
/// Returns an error naming the first argument that is wrong.
pub fn check_args<B>(kernel: Kernel, args: &[Arg<'_, B>]) -> Result<()> {
    let params = parameters(kernel)?;
    if params.len() != args.len() {
        return Err(Error::invalid(format!(
            "{} takes {} arguments, not {}",
            kernel.name(),
            params.len(),
            args.len()
        )));
    }
    for (i, (param, arg)) in params.iter().zip(args).enumerate() {
        if param.kind != arg.kind() {
            return Err(Error::invalid(format!(
                "{}: argument {i} ({} {}) is {:?}, not {:?}",
                kernel.name(),
                param.ctype,
                param.name,
                arg.kind(),
                param.kind
            )));
        }
    }
    Ok(())
}

/// A device that runs the kernels of `ops.rs` on buffers it owns. Calls are in order: a launch
/// sees the effect of every call before it, and a download waits for the launches before it.
pub trait Device {
    /// A block of device memory.
    type Buffer;

    /// A buffer of `n` zeroed `f32`.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot make it.
    fn alloc_f32(&mut self, n: usize) -> Result<Self::Buffer>;

    /// A buffer of `n` zeroed `i32`.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot make it.
    fn alloc_i32(&mut self, n: usize) -> Result<Self::Buffer>;

    /// A buffer of `n` zeroed `f64`.
    ///
    /// # Errors
    ///
    /// Returns an error if the device cannot make it.
    fn alloc_f64(&mut self, n: usize) -> Result<Self::Buffer>;

    /// Copies `data` into a buffer of `f32` of the same length.
    ///
    /// # Errors
    ///
    /// Returns an error if the length differs or the copy fails.
    fn upload_f32(&mut self, buffer: &mut Self::Buffer, data: &[f32]) -> Result<()>;

    /// Copies `data` into a buffer of `i32` of the same length.
    ///
    /// # Errors
    ///
    /// Returns an error if the length differs or the copy fails.
    fn upload_i32(&mut self, buffer: &mut Self::Buffer, data: &[i32]) -> Result<()>;

    /// Copies `data` into a buffer of `f64` of the same length.
    ///
    /// # Errors
    ///
    /// Returns an error if the length differs or the copy fails.
    fn upload_f64(&mut self, buffer: &mut Self::Buffer, data: &[f64]) -> Result<()>;

    /// Copies a buffer of `f32` into `out`, which has its length, after the launches before it.
    ///
    /// # Errors
    ///
    /// Returns an error if the length differs or the copy fails.
    fn download_f32(&mut self, buffer: &Self::Buffer, out: &mut [f32]) -> Result<()>;

    /// Runs `kernel` with this geometry and these arguments (see [`check_args`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the arguments are not the kernel's or the launch fails.
    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, Self::Buffer>],
    ) -> Result<()>;

    /// Waits until every launch so far has finished. A device that runs each launch to its end
    /// before `launch` returns has nothing to wait for, and this is its default; a card runs
    /// launches behind the host's back and waits here (the profile asks, to time each launch).
    ///
    /// # Errors
    ///
    /// Returns an error if a launch that was waited for failed.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_list_is_the_entry_list_in_order() {
        for (i, kernel) in Kernel::ALL.iter().enumerate() {
            assert_eq!(*kernel as usize, i);
            assert_eq!(kernel.name(), ops::ENTRIES[i]);
        }
    }

    fn kinds(kernel: Kernel) -> Vec<ArgKind> {
        parameters(kernel).unwrap().iter().map(|p| p.kind).collect()
    }

    #[test]
    fn every_kernel_declaration_is_read_and_a_few_are_spelled_out() {
        use ArgKind::{Buffer as B, F32, I32, I64};
        for kernel in Kernel::ALL {
            assert!(!parameters(kernel).unwrap().is_empty(), "{kernel:?}");
        }
        assert_eq!(kinds(Kernel::Matmul), vec![B, B, B, I32, I32, I32, I32, I32, I32, I32, F32]);
        assert_eq!(kinds(Kernel::EmbedFwd), vec![B, B, B, I32, I32]);
        assert_eq!(kinds(Kernel::Sumsq), vec![B, I64, B]);
        assert_eq!(kinds(Kernel::ClipFactor), vec![B, F32, B]);
        assert_eq!(kinds(Kernel::SwigluFwd), vec![B, B, B, I64]);
        assert_eq!(kinds(Kernel::Adamw), vec![B, B, B, B, I64, B, F32, F32, F32, F32, F32, F32]);
        assert_eq!(kinds(Kernel::AttnBwdDkv).len(), 13);
        let p = parameters(Kernel::Matmul).unwrap();
        assert_eq!((p[0].ctype.as_str(), p[0].name.as_str()), ("const float*", "a"));
        assert_eq!((p[2].ctype.as_str(), p[2].name.as_str()), ("float*", "c"));
        assert_eq!(p[3].ctype, "int");
        let ids = parameters(Kernel::EmbedFwd).unwrap();
        assert_eq!(ids[1].ctype, "const int*");
        let acc = parameters(Kernel::Sumsq).unwrap();
        assert_eq!(acc[2].ctype, "double*");
        assert_eq!(parameters(Kernel::Sumsq).unwrap()[1].ctype, "long long");
    }

    #[test]
    fn an_argument_list_is_checked_for_its_length_and_every_kind() {
        let buffer = 0u8;
        let good = [
            Arg::Buffer(&buffer),
            Arg::Buffer(&buffer),
            Arg::Buffer(&buffer),
            Arg::I32(1),
            Arg::I32(1),
        ];
        assert!(check_args(Kernel::EmbedFwd, &good).is_ok());
        let short = [Arg::Buffer(&buffer), Arg::Buffer(&buffer)];
        assert!(check_args(Kernel::EmbedFwd, &short)
            .unwrap_err()
            .to_string()
            .contains("takes 5 arguments, not 2"));
        let wrong = [
            Arg::Buffer(&buffer),
            Arg::Buffer(&buffer),
            Arg::Buffer(&buffer),
            Arg::I64(1),
            Arg::I32(1),
        ];
        let error = check_args(Kernel::EmbedFwd, &wrong).unwrap_err().to_string();
        assert!(
            error.contains("argument 3") && error.contains("I64") && error.contains("I32"),
            "{error}"
        );
        let number_for_buffer =
            [Arg::I32(0), Arg::Buffer(&buffer), Arg::Buffer(&buffer), Arg::I32(1), Arg::I32(1)];
        assert!(check_args(Kernel::EmbedFwd, &number_for_buffer).is_err());
    }

    #[test]
    fn a_type_that_cannot_be_launched_is_refused_when_the_declaration_is_read() {
        assert!(parse_param("double x").is_err());
        assert!(parse_param("").is_err());
        assert_eq!(parse_param("float *p").unwrap().ctype, "float*");
        assert_eq!(parse_param("const double* acc").unwrap().kind, ArgKind::Buffer);
    }
}
