use super::method_trait::MethodBridgeGenerator;
use crate::config::ConfigTypeDimLayout;
use quote::{ToTokens, format_ident, quote};

/// Code generator for the `data()` method on `View<T,D,L,HostSpace>`.
pub struct DataHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> DataHostMethod<'a> {
    /// Creates a new `DataHostMethod` from the given view configuration.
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

/// Sub-config of `DataHostMethod`
///
/// Generates the Rust `data()` impl for host views.
struct DataHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let data_type = &self.config.get_data_type();
        let fn_data_host_ident = format_ident!("data_{}", &self.config.get_host_extension());

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn data(&self) -> *const #data_type {
                match &self.view_holder {
                    ViewHolder::#host_view_holder_extension_ident(v) => unsafe {#fn_data_host_ident(v.clone())},
                    _ => unreachable!(),
                }
            }
        });
    }
}

/// Sub-config of `DataHostMethod`
///
/// Generates the CXX bridge `data()` function declaration for host views.
struct DataHostMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataHostMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let fn_data_host_ident = format_ident!("data_{}", &self.config.get_host_extension());
        let data_type = &self.config.get_data_type();

        tokens.extend(quote!{
            #[allow(dead_code)]
            unsafe fn #fn_data_host_ident(view: SharedPtr<#host_view_holder_ident>) -> *const #data_type;
        });
    }
}

/// Sub-config of `DataHostMethod`
///
/// Generates the C++ `data()` implementation for host views.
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
const {cpp_type}* data_{host_extension}(std::shared_ptr<ViewHolder_{host_extension}> view) {{
    return view->get_view().data();
}}
"
        )
    }
}

/// Code generator for the `data()` method on `View<T,D,L,DeviceSpace>`.
pub struct DataDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> DataDeviceMethod<'a> {
    /// Creates a new `DataDeviceMethod` from the given view configuration.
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

/// Sub-config of `DataDeviceMethod`
///
/// Generates the Rust `data()` impl for device views.
struct DataDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();
        let data_type = &self.config.get_data_type();
        let fn_data_device_ident = format_ident!("data_{}", &self.config.get_device_extension());

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn data(&self) -> *const #data_type {
                match &self.view_holder {
                    ViewHolder::#device_view_holder_extension_ident(v) => unsafe {#fn_data_device_ident(v.clone())},
                    _ => unreachable!(),
                }
            }
        });
    }
}

/// Sub-config of `DataDeviceMethod`
///
/// Generates the CXX bridge `data()` function declaration for device views.
struct DataDeviceMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for DataDeviceMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let fn_data_device_ident = format_ident!("data_{}", &self.config.get_device_extension());
        let data_type = &self.config.get_data_type();

        tokens.extend(quote!{
            #[allow(dead_code)]
            unsafe fn #fn_data_device_ident(view: SharedPtr<#device_view_holder_ident>) -> *const #data_type;
        });
    }
}

/// Sub-config of `DataDeviceMethod`
///
/// Generates the C++ `data()` implementation for device views.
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
const {cpp_type}* data_{device_extension}(std::shared_ptr<ViewHolder_{device_extension}> view) {{
    return view->get_view().data();
}}
"
        )
    }
}
