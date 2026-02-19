use proc_macro2::Group;
use quote::{ToTokens, TokenStreamExt, quote};

use crate::{config::ConfigTypeDimLayout, method_trait::MethodBridgeGenerator};

// Core struct for the .get_view() method's implementation for the HOST view, to be used in view_gen.rs
pub struct GetViewHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> GetViewHostMethod<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        GetViewHostMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for GetViewHostMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        GetViewHostMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        GetViewHostMethodDeclConfig {}
    }
    fn get_cpp_config(&self) -> impl ToString {
        GetViewHostMethodCPPConfig {}
    }
}

// Sub-config of the GetViewHostMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct GetViewHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for GetViewHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();

        tokens.append(Group::new(
            proc_macro2::Delimiter::None,
            quote! {
                #[allow(dead_code)]
                pub fn get_view(&self) -> *const #host_view_holder_ident {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }
            },
        ));
    }
}

// Sub-config of the GetViewHostMethod struct, handling the generation of it's function declaration in the Cxx bridge.
// Here it is empty, because the get_view() method is pure Rust, there is no C++ background, so no function declaration in the Cxx bridge.
pub struct GetViewHostMethodDeclConfig {}

impl ToTokens for GetViewHostMethodDeclConfig {
    #[allow(unused_variables)]
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        ()
    }
}

// Sub-config of the GetViewHostMethod struct, handling the generation of it's C++ implementation.
// Here it is empty, because the get_view() method is pure Rust, there is no C++ background, so no function implementation on the C++ side.
struct GetViewHostMethodCPPConfig {}

#[allow(clippy::to_string_trait_impl)]
impl ToString for GetViewHostMethodCPPConfig {
    fn to_string(&self) -> String {
        String::default()
    }
}

// Core struct for the .extent() method's implementation for the DEVICE view, to be used in view_gen.rs
pub struct GetViewDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> GetViewDeviceMethod<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        GetViewDeviceMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for GetViewDeviceMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        GetViewDeviceMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        GetViewDeviceMethodDeclConfig {}
    }
    fn get_cpp_config(&self) -> impl ToString {
        GetViewDeviceMethodCPPConfig {}
    }
}

// Sub-config of the GetViewDeviceMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct GetViewDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for GetViewDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        tokens.append(Group::new(
            proc_macro2::Delimiter::None,
            quote! {
                #[allow(dead_code)]
                pub fn get_view(&self) -> *const #device_view_holder_ident {
                    match self.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }
            },
        ));
    }
}

// Sub-config of the GetViewDeviceMethod struct, handling the generation of it's function declaration in the Cxx bridge.
// Here it is empty, because the get_view() method is pure Rust, there is no C++ background, so no function declaration in the Cxx bridge.
struct GetViewDeviceMethodDeclConfig {}

impl ToTokens for GetViewDeviceMethodDeclConfig {
    #[allow(unused_variables)]
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        ()
    }
}

// Sub-config of the GetViewDeviceMethod struct, handling the generation of it's C++ implementation.
// Here it is empty, because the get_view() method is pure Rust, there is no C++ background, so no function implementation on the C++ side.
struct GetViewDeviceMethodCPPConfig {}

#[allow(clippy::to_string_trait_impl)]
impl ToString for GetViewDeviceMethodCPPConfig {
    fn to_string(&self) -> String {
        String::default()
    }
}
