use proc_macro2::Group;
use quote::{ToTokens, TokenStreamExt, format_ident, quote};

use crate::{config::ConfigTypeDimLayout, method_trait::MethodBridgeGenerator};

// Core struct for the .extent() method's implementation for the HOST view, to be used in view_gen.rs
pub struct ExtentHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ExtentHostMethod<'a> {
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

// Sub-config of the ExtentHostMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct ExtentHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let dim_ty = format_ident!("{}", &self.config.get_dimension_string());
        let fn_extent_host_ident = format_ident!("extent_{}", &self.config.get_host_extension());

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {
            #[allow(dead_code)]
            pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                if dim < #dim_ty::NDIM {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => Ok(unsafe {#fn_extent_host_ident(v as *const _, dim as i32)}),
                            _ => unreachable!(),
                    }
                } else {
                    Err("Extent dimension out of range.")
                }
            }
        }));
    }
}

// Sub-config of the ExtentHostMethod struct, handling the generation of it's function declaration in the Cxx bridge.
pub struct ExtentHostMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentHostMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let fn_extent_host_ident = format_ident!("extent_{}", &self.config.get_host_extension());
        tokens.append(Group::new(proc_macro2::Delimiter::None, quote!{
            #[allow(dead_code)]
            unsafe fn #fn_extent_host_ident(view: *const #host_view_holder_ident, dim: i32) -> usize;
        }));
    }
}

// Sub-config of the ExtentHostMethod struct, handling the generation of it's C++ implementation.
struct ExtentHostMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for ExtentHostMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let host_extension = &self.config.get_host_extension();
        format!(
            "
size_t extent_{host_extension}(const ViewHolder_{host_extension}* view, int dim) {{
    return view->get_view().extent(dim);
}}
            "
        )
    }
}

// Core struct for the .extent() method's implementation for the DEVICE view, to be used in view_gen.rs
pub struct ExtentDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ExtentDeviceMethod<'a> {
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

// Sub-config of the ExtentDeviceMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct ExtentDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();
        let dim_ty = format_ident!("{}", &self.config.get_dimension_string());
        let fn_extent_device_ident =
            format_ident!("extent_{}", &self.config.get_device_extension());

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {
            #[allow(dead_code)]
            pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                if dim < #dim_ty::NDIM {
                    match self.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v) => Ok(unsafe {#fn_extent_device_ident(v as *const _, dim as i32)}),
                            _ => unreachable!(),
                    }
                } else {
                    Err("Extent dimension out of range.")
                }
            }
        }));
    }
}

// Sub-config of the ExtentDeviceMethod struct, handling the generation of it's function declaration in the Cxx bridge.
struct ExtentDeviceMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for ExtentDeviceMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let fn_extent_device_ident =
            format_ident!("extent_{}", &self.config.get_device_extension());
        tokens.append(Group::new(proc_macro2::Delimiter::None, quote!{
            #[allow(dead_code)]
            unsafe fn #fn_extent_device_ident(view: *const #device_view_holder_ident, dim: i32) -> usize;
        }));
    }
}

// Sub-config of the ExtentDeviceMethod struct, handling the generation of it's C++ implementation.
struct ExtentDeviceMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for ExtentDeviceMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let device_extension = &self.config.get_device_extension();
        format!(
            "
size_t extent_{device_extension}(const ViewHolder_{device_extension}* view, int dim) {{
    return view->get_view().extent(dim);
}}
            "
        )
    }
}
