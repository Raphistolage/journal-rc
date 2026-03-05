use super::method_trait::MethodBridgeGenerator;
use crate::config::ConfigTypeDimLayout;
use quote::{ToTokens, format_ident, quote};

/// Code generator for the `from_shape()` method on `View<T,D,L,HostSpace>`.
pub struct FromShapeHostMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> FromShapeHostMethod<'a> {
    /// Creates a new `FromShapeHostMethod` from the given view configuration.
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

/// Sub-config of `FromShapeHostMethod`
///
/// Generates the Rust `from_shape()` impl for host views.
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

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                let dims: #dim_ty = shape.into();
                Self{
                    view_holder: ViewHolder::#host_view_holder_extension_ident(unsafe {#fn_create_host_ident(dims.into(), data)}),
                    _marker: PhantomData,
                }
            }
        });
    }
}

/// Sub-config of `FromShapeHostMethod`
///
/// Generates the CXX bridge `create_view()` function declaration for host views.
pub struct FromShapeHostMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for FromShapeHostMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let fn_create_host_ident =
            format_ident!("create_view_{}", &self.config.get_host_extension());
        let data_type = &self.config.get_data_type();

        tokens.extend(quote!{
            #[allow(dead_code)]
            unsafe fn #fn_create_host_ident(dimensions: Vec<usize>,s: &[#data_type]) -> SharedPtr<#host_view_holder_ident>;
        });
    }
}

/// Sub-config of `FromShapeHostMethod`
///
/// Generates the C++ `create_view()` implementation for host views.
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
        let conditional_comma = &self.config.get_conditional_comma();

        format!(
"
std::shared_ptr<ViewHolder_{host_extension}> create_view_{host_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_host_view_ty_str} host_view(\"krokkos_view_{host_extension}\"{conditional_comma}{dimensions_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(){conditional_comma}{dimensions_args});
    Kokkos::deep_copy(host_view, rust_view);
    return std::shared_ptr<ViewHolder_{host_extension}>(new ViewHolder_{host_extension}(host_view));
}}
"
        )
    }
}

/// Code generator for the `from_shape()` method on `View<T,D,L,DeviceSpace>`.
pub struct FromShapeDeviceMethod<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> FromShapeDeviceMethod<'a> {
    /// Creates a new `FromShapeDeviceMethod` from the given view configuration.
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

/// Sub-config of `FromShapeDeviceMethod`
///
/// Generates the Rust `from_shape()` impl for device views.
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

        tokens.extend(quote! {
            #[allow(dead_code)]
            pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                let dims: #dim_ty = shape.into();
                Self{
                    view_holder: ViewHolder::#device_view_holder_extension_ident(unsafe {#fn_create_device_ident(dims.into(), data)}),
                    _marker: PhantomData,
                }
            }
        });
    }
}

/// Sub-config of `FromShapeDeviceMethod`
///
/// Generates the CXX bridge `create_view()` function declaration for device views.
struct FromShapeDeviceMethodDeclConfig<'a> {
    config: &'a ConfigTypeDimLayout,
}

impl<'a> ToTokens for FromShapeDeviceMethodDeclConfig<'a> {
    fn to_tokens(&self, tokens: &mut proc_macro2::TokenStream) {
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let fn_create_device_ident =
            format_ident!("create_view_{}", &self.config.get_device_extension());
        let data_type = &self.config.get_data_type();

        tokens.extend(quote!{
            #[allow(dead_code)]
            unsafe fn #fn_create_device_ident(dimensions: Vec<usize>,s: &[#data_type]) -> SharedPtr<#device_view_holder_ident>;
        });
    }
}

/// Sub-config of `FromShapeDeviceMethod`
///
/// Generates the C++ `create_view()` implementation for device views.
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
        let conditional_comma = &self.config.get_conditional_comma();

        format!(
"
std::shared_ptr<ViewHolder_{device_extension}> create_view_{device_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_device_view_ty_str} device_view(\"krokkos_view_{device_extension}\"{conditional_comma}{dimensions_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(){conditional_comma}{dimensions_args});
    Kokkos::deep_copy(device_view, rust_view);
    return std::shared_ptr<ViewHolder_{device_extension}>(new ViewHolder_{device_extension}(device_view));
}}
"
        )
    }
}
