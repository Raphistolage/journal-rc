use proc_macro2::Group;
use quote::{ToTokens, TokenStreamExt, format_ident, quote};

use crate::{config::ConfigTypeDimLayout, method_trait::MethodBridgeGenerator};

// Core struct for the .data() method's implementation for the HOST view, to be used in view_gen.rs
pub struct DataHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> DataHostMethod<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        DataHostMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for DataHostMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        DataHostMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        DataHostMethodDeclConfig {
            config: self.config,
        }
    }
    fn get_cpp_config(&self) -> impl ToString {
        DataHostMethodCPPConfig {
            config: self.config,
        }
    }
}

// Sub-config of the DataHostMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct DataHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let data_type = &self.config.get_data_type();
        let fn_data_host_ident = format_ident!("data_{}", &self.config.get_host_extension());

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {
            #[allow(dead_code)]
            pub fn data(&self) -> *const #data_type {
                match self.view_holder {
                    ViewHolder::#host_view_holder_extension_ident(v) => unsafe {#fn_data_host_ident(v as *const _)},
                    _ => unreachable!(),
                }
            }
        }));
    }
}

// Sub-config of the DataHostMethod struct, handling the generation of it's function declaration in the Cxx bridge.
struct DataHostMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataHostMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let fn_data_host_ident = format_ident!("data_{}", &self.config.get_host_extension());
        let data_type = &self.config.get_data_type();

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote!{
            #[allow(dead_code)]
            unsafe fn #fn_data_host_ident(view: *const #host_view_holder_ident) -> *const #data_type;
        }));
    }
}

// Sub-config of the DataHostMethod struct, handling the generation of it's C++ implementation.
struct DataHostMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for DataHostMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let host_extension = &self.config.get_host_extension();
        let cpp_type = &self.config.get_cpp_type();
        format!(
            "
const {cpp_type}* data_{host_extension}(const ViewHolder_{host_extension}* view) {{
    return view->get_view().data();
}}
        "
        )
    }
}

// Core struct for the .data() method's implementation for the DEVICE view, to be used in view_gen.rs
pub struct DataDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> DataDeviceMethod<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        DataDeviceMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for DataDeviceMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        DataDeviceMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        DataDeviceMethodDeclConfig {
            config: self.config,
        }
    }
    fn get_cpp_config(&self) -> impl ToString {
        DataDeviceMethodCPPConfig {
            config: self.config,
        }
    }
}

// Sub-config of the DataDeviceMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct DataDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();
        let data_type = &self.config.get_data_type();
        let fn_data_device_ident = format_ident!("data_{}", &self.config.get_device_extension());

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {
            #[allow(dead_code)]
            pub fn data(&self) -> *const #data_type {
                match self.view_holder {
                    ViewHolder::#device_view_holder_extension_ident(v) => unsafe {#fn_data_device_ident(v as *const _)},
                    _ => unreachable!(),
                }
            }
        }));
    }
}

// Sub-config of the DataDeviceMethod struct, handling the generation of it's function declaration in the Cxx bridge.
struct DataDeviceMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataDeviceMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let fn_data_device_ident = format_ident!("data_{}", &self.config.get_device_extension());
        let data_type = &self.config.get_data_type();

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote!{
            #[allow(dead_code)]
            unsafe fn #fn_data_device_ident(view: *const #device_view_holder_ident) -> *const #data_type;
        }));
    }
}

// Sub-config of the DataDeviceMethod struct, handling the generation of it's C++ implementation.
struct DataDeviceMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for DataDeviceMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let device_extension = &self.config.get_device_extension();
        let cpp_type = &self.config.get_cpp_type();
        format!(
            "
const {cpp_type}* data_{device_extension}(const ViewHolder_{device_extension}* view) {{
    return view->get_view().data();
}}
        "
        )
    }
}
