// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tpu.md, section "pjrt.rs"
// ============================================================================
//! The calls of the PJRT C API that the probe needs, over a plugin (`libtpu.so` on a TPU)
//! loaded at run time. Function positions and argument layouts follow `pjrt_c_api.h` of
//! openxla/xla at commit db7aa29e0cf6499ea23258269c4fc31c49b2d155.
#![allow(unsafe_code)]

use std::ffi::{CStr, CString};
use std::mem::size_of;
use std::os::raw::{c_char, c_int, c_void};
use std::ptr::{null, null_mut};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
// C strings (the `c"..."` form needs a newer Rust than the oldest the project checks).
const ENTRY: &[u8] = b"GetPjrtApi\0";
const MLIR: &[u8] = b"mlir\0";

/// Positions of the functions in the `PJRT_Api` table.
mod at {
    pub const ERROR_DESTROY: usize = 0;
    pub const ERROR_MESSAGE: usize = 1;
    pub const PLUGIN_INITIALIZE: usize = 3;
    pub const EVENT_DESTROY: usize = 5;
    pub const EVENT_AWAIT: usize = 8;
    pub const CLIENT_CREATE: usize = 10;
    pub const CLIENT_DESTROY: usize = 11;
    pub const CLIENT_PLATFORM_NAME: usize = 12;
    pub const CLIENT_ADDRESSABLE_DEVICES: usize = 16;
    pub const CLIENT_COMPILE: usize = 20;
    pub const BUFFER_FROM_HOST: usize = 22;
    pub const EXECUTABLE_DESTROY: usize = 50;
    pub const EXECUTE: usize = 55;
    pub const BUFFER_DESTROY: usize = 58;
    pub const BUFFER_TO_HOST: usize = 70;
    /// The number of positions the table must have.
    pub const NEEDED: usize = BUFFER_TO_HOST + 1;
}

/// `PJRT_Buffer_Type_F32`.
const F32: c_int = 11;

/// A serialized `CompileOptionsProto`: `executable_build_options` (field 3) holding
/// `num_replicas` (field 4) 1 and `num_partitions` (field 5) 1.
const COMPILE_OPTIONS: [u8; 6] = [0x1a, 0x04, 0x20, 0x01, 0x28, 0x01];

#[repr(C)]
struct ApiHead {
    struct_size: usize,
    extension_start: *mut c_void,
    version_struct_size: usize,
    version_extension_start: *mut c_void,
    major: c_int,
    minor: c_int,
}

/// Declares an argument struct of the API: `struct_size` and `extension_start`, then the fields.
macro_rules! args {
    ($name:ident { $($field:ident: $type:ty),* }) => {
        #[repr(C)]
        struct $name {
            struct_size: usize,
            extension_start: *mut c_void,
            $($field: $type),*
        }
        impl $name {
            /// All zero (null pointers, no options) except the size.
            fn zeroed() -> Self {
                // Safety: every field is an integer, a bool or a raw pointer, for which zero is valid.
                let mut args: Self = unsafe { std::mem::zeroed() };
                args.struct_size = size_of::<Self>();
                args
            }
        }
    };
}

args!(Plain {});
args!(ErrorArgs { error: *const c_void });
args!(MessageArgs { error: *const c_void, message: *const c_char, message_size: usize });
args!(EventArgs { event: *mut c_void });
args!(CreateArgs {
    create_options: *const c_void, num_options: usize, kv_get: *const c_void,
    kv_get_arg: *mut c_void, kv_put: *const c_void, kv_put_arg: *mut c_void,
    client: *mut c_void, kv_try_get: *const c_void, kv_try_get_arg: *mut c_void
});
args!(ClientArgs { client: *mut c_void });
args!(PlatformArgs { client: *mut c_void, name: *const c_char, name_size: usize });
args!(DevicesArgs { client: *mut c_void, devices: *const *mut c_void, count: usize });
args!(Program { code: *const c_char, code_size: usize, format: *const c_char, format_size: usize });
args!(CompileArgs {
    client: *mut c_void, program: *const Program, options: *const u8, options_size: usize,
    executable: *mut c_void
});
args!(ExecutableArgs { executable: *mut c_void });
args!(ExecuteOptions {
    send_callbacks: *mut c_void, recv_callbacks: *mut c_void, num_send_ops: usize,
    num_recv_ops: usize, launch_id: c_int, non_donatable: *const i64, num_non_donatable: usize,
    context: *mut c_void, call_location: *const c_char, num_tasks: usize, task_ids: *mut c_int,
    incarnation_ids: *mut i64, multi_slice: *const c_void, major_to_minor: bool,
    hlo_callbacks: *mut c_void, num_hlo_callbacks: usize, custom_options: *const c_void,
    num_custom_options: usize
});
args!(ExecuteArgs {
    executable: *mut c_void, options: *mut ExecuteOptions,
    argument_lists: *const *const *mut c_void, num_devices: usize, num_args: usize,
    output_lists: *const *mut *mut c_void, events: *mut *mut c_void, device: *mut c_void
});
args!(FromHostArgs {
    client: *mut c_void, data: *const c_void, kind: c_int, dims: *const i64, num_dims: usize,
    byte_strides: *const i64, num_byte_strides: usize, semantics: c_int, device: *mut c_void,
    memory: *mut c_void, layout: *mut c_void, done: *mut c_void, buffer: *mut c_void
});
args!(BufferArgs { buffer: *mut c_void });
args!(ToHostArgs {
    src: *mut c_void, host_layout: *mut c_void, dst: *mut c_void, dst_size: usize,
    event: *mut c_void
});

/// A loaded plugin. The library is never closed: a plugin keeps threads of its own.
pub struct Plugin {
    api: *const ApiHead,
}

impl Plugin {
    /// Loads the plugin at `path` and initializes it.
    ///
    /// # Errors
    ///
    /// The library cannot be loaded, is not a PJRT plugin, or has too old a function table.
    pub fn load(path: &str) -> Result<Plugin, String> {
        let name =
            CString::new(path).map_err(|_| "the plugin path holds a zero byte".to_string())?;
        // Safety: `name` is a C string; the flags are a constant of dlopen.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(format!("cannot load {path}: {}", last_dl_error()));
        }
        // Safety: the handle is open and the symbol name is a C string.
        let symbol = unsafe { dlsym(handle, ENTRY.as_ptr().cast()) };
        if symbol.is_null() {
            return Err(format!("{path} is not a PJRT plugin: {}", last_dl_error()));
        }
        // Safety: a PJRT plugin exports `const PJRT_Api* GetPjrtApi()`.
        let get: unsafe extern "C" fn() -> *const ApiHead = unsafe { std::mem::transmute(symbol) };
        // Safety: the function takes no argument and returns a pointer that lives as long as the library.
        let api = unsafe { get() };
        if api.is_null() {
            return Err(format!("{path} gave no function table"));
        }
        // Safety: the table starts with these fields.
        let size = unsafe { (*api).struct_size };
        let needed = size_of::<ApiHead>() + at::NEEDED * size_of::<*const c_void>();
        if size < needed {
            return Err(format!(
                "{path} has a function table of {size} bytes, {needed} are needed"
            ));
        }
        let plugin = Plugin { api };
        plugin.call(at::PLUGIN_INITIALIZE, &mut Plain::zeroed())?;
        Ok(plugin)
    }

    /// The version of the API the plugin speaks, `(major, minor)`.
    pub fn version(&self) -> (i32, i32) {
        // Safety: checked in `load`.
        unsafe { ((*self.api).major, (*self.api).minor) }
    }

    fn function(&self, index: usize) -> *const c_void {
        // Safety: `load` checked that the table holds at least `at::NEEDED` functions.
        unsafe {
            let table = self.api.cast::<u8>().add(size_of::<ApiHead>()).cast::<*const c_void>();
            *table.add(index)
        }
    }

    /// Calls a function that returns an error or null.
    fn call<A>(&self, index: usize, args: &mut A) -> Result<(), String> {
        let function = self.function(index);
        if function.is_null() {
            return Err(format!("the plugin lacks function {index}"));
        }
        // Safety: the position holds a function taking a pointer to its argument struct, which `A` is.
        let error = unsafe {
            let call: unsafe extern "C" fn(*mut A) -> *mut c_void = std::mem::transmute(function);
            call(args)
        };
        if error.is_null() {
            return Ok(());
        }
        let message = self.message(error);
        let mut destroy = ErrorArgs::zeroed();
        destroy.error = error;
        self.call_void(at::ERROR_DESTROY, &mut destroy);
        Err(message)
    }

    fn call_void<A>(&self, index: usize, args: &mut A) {
        let function = self.function(index);
        // Safety: as in `call`, for the two functions that return nothing.
        unsafe {
            let call: unsafe extern "C" fn(*mut A) = std::mem::transmute(function);
            call(args);
        }
    }

    fn message(&self, error: *const c_void) -> String {
        let mut args = MessageArgs::zeroed();
        args.error = error;
        self.call_void(at::ERROR_MESSAGE, &mut args);
        text(args.message, args.message_size)
    }

    fn wait(&self, event: *mut c_void) -> Result<(), String> {
        let mut args = EventArgs::zeroed();
        args.event = event;
        let done = self.call(at::EVENT_AWAIT, &mut args);
        self.call(at::EVENT_DESTROY, &mut args)?;
        done
    }
}

fn last_dl_error() -> String {
    // Safety: dlerror returns null or a C string that is valid until the next dl call.
    let message = unsafe { dlerror() };
    if message.is_null() {
        return "unknown error".to_string();
    }
    // Safety: not null, and a C string.
    unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
}

fn text(data: *const c_char, size: usize) -> String {
    if data.is_null() {
        return String::new();
    }
    // Safety: the API gives a pointer to `size` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size) };
    String::from_utf8_lossy(bytes).into_owned()
}

/// A client of the plugin and the first device it can address.
pub struct Client<'p> {
    plugin: &'p Plugin,
    client: *mut c_void,
    device: *mut c_void,
    devices: usize,
}

impl<'p> Client<'p> {
    /// # Errors
    ///
    /// The plugin cannot make a client (no device) or the client has no device to address.
    pub fn new(plugin: &'p Plugin) -> Result<Client<'p>, String> {
        let mut create = CreateArgs::zeroed();
        plugin.call(at::CLIENT_CREATE, &mut create)?;
        let mut client = Client { plugin, client: create.client, device: null_mut(), devices: 0 };
        let mut devices = DevicesArgs::zeroed();
        devices.client = client.client;
        plugin.call(at::CLIENT_ADDRESSABLE_DEVICES, &mut devices)?;
        if devices.count == 0 || devices.devices.is_null() {
            return Err("the plugin has no device".to_string());
        }
        // Safety: the array holds `count` devices, and `count` is at least 1.
        client.device = unsafe { *devices.devices };
        client.devices = devices.count;
        Ok(client)
    }

    /// The number of devices this process can address; the probe uses the first.
    pub fn devices(&self) -> usize {
        self.devices
    }

    /// The platform's name, such as `tpu` or `cpu`.
    ///
    /// # Errors
    ///
    /// The plugin refuses the call.
    pub fn platform(&self) -> Result<String, String> {
        let mut args = PlatformArgs::zeroed();
        args.client = self.client;
        self.plugin.call(at::CLIENT_PLATFORM_NAME, &mut args)?;
        Ok(text(args.name, args.name_size))
    }

    /// Compiles a StableHLO module written as MLIR text, for one device.
    ///
    /// # Errors
    ///
    /// The compiler refuses the program; its message is given.
    pub fn compile(&self, mlir: &str) -> Result<Executable<'_>, String> {
        let mut program = Program::zeroed();
        program.code = mlir.as_ptr().cast();
        program.code_size = mlir.len();
        program.format = MLIR.as_ptr().cast();
        program.format_size = MLIR.len() - 1;
        let mut args = CompileArgs::zeroed();
        args.client = self.client;
        args.program = &program;
        args.options = COMPILE_OPTIONS.as_ptr();
        args.options_size = COMPILE_OPTIONS.len();
        self.plugin.call(at::CLIENT_COMPILE, &mut args)?;
        Ok(Executable { plugin: self.plugin, executable: args.executable })
    }

    /// Copies a matrix of `rows` by `cols` to the device.
    ///
    /// # Errors
    ///
    /// The data does not fit the shape, or the device refuses the buffer.
    pub fn upload(&self, data: &[f32], rows: usize, cols: usize) -> Result<Buffer<'_>, String> {
        if data.len() != rows * cols {
            return Err(format!("{} values for a {rows} by {cols} matrix", data.len()));
        }
        let dims = [rows as i64, cols as i64];
        let mut args = FromHostArgs::zeroed();
        args.client = self.client;
        args.data = data.as_ptr().cast();
        args.kind = F32;
        args.dims = dims.as_ptr();
        args.num_dims = dims.len();
        args.byte_strides = null();
        args.device = self.device;
        self.plugin.call(at::BUFFER_FROM_HOST, &mut args)?;
        let buffer = Buffer { plugin: self.plugin, buffer: args.buffer };
        // The host data may be read until this event: wait before `data` can go away.
        self.plugin.wait(args.done)?;
        Ok(buffer)
    }
}

impl Drop for Client<'_> {
    fn drop(&mut self) {
        let mut args = ClientArgs::zeroed();
        args.client = self.client;
        let _ = self.plugin.call(at::CLIENT_DESTROY, &mut args);
    }
}

/// A compiled program.
pub struct Executable<'c> {
    plugin: &'c Plugin,
    executable: *mut c_void,
}

impl<'c> Executable<'c> {
    /// Runs the program, which has one result, and returns when the device has finished.
    ///
    /// # Errors
    ///
    /// The device refuses the arguments or the run fails.
    pub fn run(&self, arguments: &[&Buffer<'_>]) -> Result<Buffer<'c>, String> {
        let pointers: Vec<*mut c_void> = arguments.iter().map(|b| b.buffer).collect();
        let per_device: [*const *mut c_void; 1] = [pointers.as_ptr()];
        let mut result: [*mut c_void; 1] = [null_mut()];
        let results: [*mut *mut c_void; 1] = [result.as_mut_ptr()];
        let mut done: [*mut c_void; 1] = [null_mut()];
        let mut options = ExecuteOptions::zeroed();
        let mut args = ExecuteArgs::zeroed();
        args.executable = self.executable;
        args.options = &mut options;
        args.argument_lists = per_device.as_ptr();
        args.num_devices = 1;
        args.num_args = pointers.len();
        args.output_lists = results.as_ptr();
        args.events = done.as_mut_ptr();
        self.plugin.call(at::EXECUTE, &mut args)?;
        let output = Buffer { plugin: self.plugin, buffer: result[0] };
        self.plugin.wait(done[0])?;
        Ok(output)
    }
}

impl Drop for Executable<'_> {
    fn drop(&mut self) {
        let mut args = ExecutableArgs::zeroed();
        args.executable = self.executable;
        let _ = self.plugin.call(at::EXECUTABLE_DESTROY, &mut args);
    }
}

/// A buffer on the device.
pub struct Buffer<'c> {
    plugin: &'c Plugin,
    buffer: *mut c_void,
}

impl Buffer<'_> {
    /// Copies a buffer of `count` 32-bit floats back.
    ///
    /// # Errors
    ///
    /// The buffer does not hold that many values or the copy fails.
    pub fn read(&self, count: usize) -> Result<Vec<f32>, String> {
        let mut data = vec![0.0f32; count];
        let mut args = ToHostArgs::zeroed();
        args.src = self.buffer;
        args.dst = data.as_mut_ptr().cast();
        args.dst_size = count * size_of::<f32>();
        self.plugin.call(at::BUFFER_TO_HOST, &mut args)?;
        self.plugin.wait(args.event)?;
        Ok(data)
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        let mut args = BufferArgs::zeroed();
        args.buffer = self.buffer;
        let _ = self.plugin.call(at::BUFFER_DESTROY, &mut args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layouts_have_the_sizes_of_the_header() {
        // 16 bytes for the two common fields, 8 for each pointer or size_t, ints padded to 8.
        assert_eq!(size_of::<ApiHead>(), 40);
        assert_eq!(size_of::<Plain>(), 16);
        assert_eq!(size_of::<CreateArgs>(), 16 + 9 * 8);
        assert_eq!(size_of::<CompileArgs>(), 16 + 5 * 8);
        assert_eq!(size_of::<ExecuteOptions>(), 16 + 18 * 8);
        assert_eq!(size_of::<ExecuteArgs>(), 16 + 8 * 8);
        assert_eq!(size_of::<FromHostArgs>(), 16 + 13 * 8);
        assert_eq!(size_of::<ToHostArgs>(), 16 + 5 * 8);
        assert_eq!(Plain::zeroed().struct_size, 16);
    }

    #[test]
    fn a_library_that_is_not_there_or_not_a_plugin_is_refused() {
        let gone = Plugin::load("/no/such/plugin.so").err().unwrap();
        assert!(gone.contains("cannot load /no/such/plugin.so"), "{gone}");
        assert!(Plugin::load("a\0b").is_err());
        let other = Plugin::load("libc.so.6").err().unwrap();
        assert!(other.contains("not a PJRT plugin"), "{other}");
    }
}
