use proc_macro2::Group;
use quote::{ToTokens, TokenStreamExt, format_ident, quote};

use crate::{config::ConfigTypeDimLayout, method_trait::MethodBridgeGenerator};

// Core struct for the .create_view() method's implementation for the HOST view, to be used in view_gen.rs
pub struct FromShapeHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> FromShapeHostMethod<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        FromShapeHostMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for FromShapeHostMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        FromShapeHostMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        FromShapeHostMethodDeclConfig {
            config: self.config,
        }
    }
    fn get_cpp_config(&self) -> impl ToString {
        FromShapeHostMethodCPPConfig {
            config: self.config,
        }
    }
}

// Sub-config of the FromShapeHostMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct FromShapeHostMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for FromShapeHostMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let dim_ty = format_ident!("{}", &self.config.get_dimension_string());
        let data_type = &self.config.get_data_type();
        let fn_create_host_ident =
            format_ident!("create_view_{}", &self.config.get_host_extension());

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {
            #[allow(dead_code)]
            pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                let dims: #dim_ty = shape.into();
                Self{
                    view_holder: ViewHolder::#host_view_holder_extension_ident(unsafe {#fn_create_host_ident(dims.into(), data)}),
                    _marker: PhantomData,
                }
            }
        }));
    }
}

// Sub-config of the FromShapeHostMethod struct, handling the generation of it's function declaration in the Cxx bridge.
pub struct FromShapeHostMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for FromShapeHostMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let fn_create_host_ident =
            format_ident!("create_view_{}", &self.config.get_host_extension());
        let data_type = &self.config.get_data_type();

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote!{
            #[allow(dead_code)]
            unsafe fn #fn_create_host_ident(dimensions: Vec<usize>,s: &[#data_type]) -> *mut #host_view_holder_ident;
        }));
    }
}

// Sub-config of the FromShapeHostMethod struct, handling the generation of it's C++ implementation.
struct FromShapeHostMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for FromShapeHostMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let host_extension = &self.config.get_host_extension();
        let cpp_type = &self.config.get_cpp_type();
        let kokkos_host_view_ty_str = &self.config.get_kokkos_host_view_ty_str();
        let dimensions_args = &self.config.get_dimensions_args();
        let kokkos_view_unmanaged_ty_str = &self.config.get_kokkos_host_view_unmanaged_ty_str();

        format!(
            "
ViewHolder_{host_extension}* create_view_{host_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_host_view_ty_str} host_view(\"krokkos_view_{host_extension}\", {dimensions_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(), {dimensions_args});
    Kokkos::deep_copy(host_view, rust_view);
    return new ViewHolder_{host_extension}(host_view);
}}
            "
        )
    }
}

// Core struct for the .create_view()) method's implementation for the DEVICE view, to be used in view_gen.rs
pub struct FromShapeDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> FromShapeDeviceMethod<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        FromShapeDeviceMethod { config }
    }
}

impl<'a> MethodBridgeGenerator for FromShapeDeviceMethod<'a> {
    fn get_method_rust_impl_config(&self) -> impl quote::ToTokens {
        FromShapeDeviceMethodRustImplConfig {
            config: self.config,
        }
    }
    fn get_method_decl_config(&self) -> impl quote::ToTokens {
        FromShapeDeviceMethodDeclConfig {
            config: self.config,
        }
    }
    fn get_cpp_config(&self) -> impl ToString {
        FromShapeDeviceMethodCPPConfig {
            config: self.config,
        }
    }
}

// Sub-config of the FromShapeDeviceMethod struct, handling the generation of it's Rust side implementation (which will be placed inside the View<T,D,L,HostSpace> impl block).
struct FromShapeDeviceMethodRustImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for FromShapeDeviceMethodRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();
        let dim_ty = format_ident!("{}", &self.config.get_dimension_string());
        let data_type = &self.config.get_data_type();
        let fn_create_device_ident =
            format_ident!("create_view_{}", &self.config.get_device_extension());

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote! {
            #[allow(dead_code)]
            pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                let dims: #dim_ty = shape.into();
                Self{
                    view_holder: ViewHolder::#device_view_holder_extension_ident(unsafe {#fn_create_device_ident(dims.into(), data)}),
                    _marker: PhantomData,
                }
            }
        }));
    }
}

// Sub-config of the FromShapeDeviceMethod struct, handling the generation of it's function declaration in the Cxx bridge.
struct FromShapeDeviceMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for FromShapeDeviceMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let fn_create_device_ident =
            format_ident!("create_view_{}", &self.config.get_device_extension());
        let data_type = &self.config.get_data_type();

        tokens.append(Group::new(proc_macro2::Delimiter::None, quote!{
            #[allow(dead_code)]
            unsafe fn #fn_create_device_ident(dimensions: Vec<usize>,s: &[#data_type]) -> *mut #device_view_holder_ident;
        }));
    }
}

// Sub-config of the FromShapeDeviceMethod struct, handling the generation of it's C++ implementation.
struct FromShapeDeviceMethodCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for FromShapeDeviceMethodCPPConfig<'a> {
    fn to_string(&self) -> String {
        let device_extension = &self.config.get_device_extension();
        let cpp_type = &self.config.get_cpp_type();
        let kokkos_device_view_ty_str = &self.config.get_kokkos_device_view_ty_str();
        let kokkos_view_unmanaged_ty_str = &self.config.get_kokkos_host_view_unmanaged_ty_str();
        let dimensions_args = &self.config.get_dimensions_args();

        format!(
            "
ViewHolder_{device_extension}* create_view_{device_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_device_view_ty_str} device_view(\"krokkos_view_{device_extension}\", {dimensions_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(), {dimensions_args});
    Kokkos::deep_copy(device_view, rust_view);
    return new ViewHolder_{device_extension}(device_view);
}}
            "
        )
    }
}
