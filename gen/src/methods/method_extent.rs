use super::method_trait::MethodBridgeGenerator;
use crate::config::ConfigTypeDimLayout;
use quote::{ToTokens, format_ident, quote};

/// Code generator for the `extent()` method on `View<T,D,L,HostSpace>`.
pub struct ExtentHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ExtentHostMethod<'a> {
    /// Creates a new `ExtentHostMethod` from the given view configuration.
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        ExtentHostMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for ExtentHostMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        ExtentHostMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        ExtentHostMethodDeclConfig {
            config: self.config,
        }
    }
    fn get_cpp_config(&self) -> impl ToString {
        ExtentHostMethodCPPConfig {
            config: self.config,
        }
    }
}

/// Sub-config of `ExtentHostMethod`
///
/// Generates the Rust `extent()` impl for host views.
struct ExtentHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let dim_ty = format_ident!("{}", &self.config.get_dimension_string());
        let fn_extent_host_ident = format_ident!("extent_{}", &self.config.get_host_extension());

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                if dim < #dim_ty::NDIM {
                    match &self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => Ok(unsafe {#fn_extent_host_ident(v.clone(), dim as i32)}),
                            _ => unreachable!(),
                    }
                } else {
                    Err("Extent dimension out of range.")
                }
            }
        });
    }
}

/// Sub-config of `ExtentHostMethod`
///
/// Generates the CXX bridge `extent()` function declaration for host views.
pub struct ExtentHostMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentHostMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let fn_extent_host_ident = format_ident!("extent_{}", &self.config.get_host_extension());
        tokens.extend(quote!{
            #[allow(dead_code)]
            unsafe fn #fn_extent_host_ident(view: SharedPtr<#host_view_holder_ident>, dim: i32) -> usize;
        });
    }
}

/// Sub-config of `ExtentHostMethod`
///
/// Generates the C++ `extent()` implementation for host views.
struct ExtentHostMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for ExtentHostMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let host_extension = &self.config.get_host_extension();
        format!(
            "
size_t extent_{host_extension}(std::shared_ptr<ViewHolder_{host_extension}> view, int dim) {{
    return view->get_view().extent(dim);
}}
"
        )
    }
}

/// Code generator for the `extent()` method on `View<T,D,L,DeviceSpace>`.
pub struct ExtentDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ExtentDeviceMethod<'a> {
    /// Creates a new `ExtentDeviceMethod` from the given view configuration.
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        ExtentDeviceMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for ExtentDeviceMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        ExtentDeviceMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        ExtentDeviceMethodDeclConfig {
            config: self.config,
        }
    }
    fn get_cpp_config(&self) -> impl ToString {
        ExtentDeviceMethodCPPConfig {
            config: self.config,
        }
    }
}

/// Sub-config of `ExtentDeviceMethod`
///
/// Generates the Rust `extent()` impl for device views.
struct ExtentDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();
        let dim_ty = format_ident!("{}", &self.config.get_dimension_string());
        let fn_extent_device_ident =
            format_ident!("extent_{}", &self.config.get_device_extension());

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                if dim < #dim_ty::NDIM {
                    match &self.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v) => Ok(unsafe {#fn_extent_device_ident(v.clone(), dim as i32)}),
                            _ => unreachable!(),
                    }
                } else {
                    Err("Extent dimension out of range.")
                }
            }
        });
    }
}

/// Sub-config of `ExtentDeviceMethod`
///
/// Generates the CXX bridge `extent()` function declaration for device views.
struct ExtentDeviceMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentDeviceMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let fn_extent_device_ident =
            format_ident!("extent_{}", &self.config.get_device_extension());
        tokens.extend(quote!{
            #[allow(dead_code)]
            unsafe fn #fn_extent_device_ident(view: SharedPtr<#device_view_holder_ident>, dim: i32) -> usize;
        });
    }
}

/// Sub-config of `ExtentDeviceMethod`
///
/// Generates the C++ `extent()` implementation for device views.
struct ExtentDeviceMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for ExtentDeviceMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let device_extension = &self.config.get_device_extension();
        format!(
            "
size_t extent_{device_extension}(std::shared_ptr<ViewHolder_{device_extension}> view, int dim) {{
    return view->get_view().extent(dim);
}}
"
        )
    }
}
