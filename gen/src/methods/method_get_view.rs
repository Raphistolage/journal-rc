use super::method_trait::MethodBridgeGenerator;
use crate::config::ConfigTypeDimLayout;
use quote::{ToTokens, quote};

/// Code generator for the `get_view()` method on `View<T,D,L,HostSpace>`.
pub struct GetViewHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> GetViewHostMethod<'a> {
    /// Creates a new `GetViewHostMethod` from the given view configuration.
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

/// Sub-config of `GetViewHostMethod`
///
/// Generates the Rust `get_view()` impl for host views.
struct GetViewHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for GetViewHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn get_view(&self) -> SharedPtr<#host_view_holder_ident> {
                match &self.view_holder {
                    ViewHolder::#host_view_holder_extension_ident(v) => v.clone(),
                    _ => unreachable!(),
                }
            }
        });
    }
}

/// Sub-config of `GetViewHostMethod`
///
/// Empty declaration config,`get_view()` is pure Rust, no CXX bridge declaration needed.
pub struct GetViewHostMethodDeclConfig {}

impl ToTokens for GetViewHostMethodDeclConfig {
    #[allow(unused_variables)]
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {}
}

/// Sub-config of `GetViewHostMethod`
///
/// Empty C++ config, `get_view()` is pure Rust, no C++ implementation needed.
struct GetViewHostMethodCPPConfig {}

#[allow(clippy::to_string_trait_impl)]
impl ToString for GetViewHostMethodCPPConfig {
    fn to_string(&self) -> String {
        String::default()
    }
}

/// Code generator for the `get_view()` method on `View<T,D,L,DeviceSpace>`.
pub struct GetViewDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> GetViewDeviceMethod<'a> {
    /// Creates a new `GetViewDeviceMethod` from the given view configuration.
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

/// Sub-config of `GetViewDeviceMethod`
///
/// Generates the Rust `get_view()` impl for device views.
struct GetViewDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for GetViewDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn get_view(&self) -> SharedPtr<#device_view_holder_ident> {
                match &self.view_holder {
                    ViewHolder::#device_view_holder_extension_ident(v) => v.clone(),
                    _ => unreachable!(),
                }
            }
        });
    }
}

/// Sub-config of `GetViewDeviceMethod`
///
/// Empty declaration config, `get_view()` is pure Rust, no CXX bridge declaration needed.
struct GetViewDeviceMethodDeclConfig {}

impl ToTokens for GetViewDeviceMethodDeclConfig {
    #[allow(unused_variables)]
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {}
}

/// Sub-config of `GetViewDeviceMethod`
///
/// Empty C++ config, `get_view()` is pure Rust, no C++ implementation needed.
struct GetViewDeviceMethodCPPConfig {}

#[allow(clippy::to_string_trait_impl)]
impl ToString for GetViewDeviceMethodCPPConfig {
    fn to_string(&self) -> String {
        String::default()
    }
}
