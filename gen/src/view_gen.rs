use crate::config::ConfigTypeDimLayout;

use crate::methods::{
    method_create_view::{FromShapeDeviceMethod, FromShapeHostMethod},
    method_data::{DataDeviceMethod, DataHostMethod},
    method_extent::{ExtentDeviceMethod, ExtentHostMethod},
    method_get_view::{GetViewDeviceMethod, GetViewHostMethod},
    method_trait::{DeviceMethods, HostMethods},
};

use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::Type;

/// Core structure for generating View configuration.
///
/// Gives access to the different parts of the view's generation configs (declaration, implementation and C++ implementation) through its methods.
pub struct ViewGenConfig<'a> {
    config: &'a ConfigTypeDimLayout,
    host_methods: Vec<HostMethods<'a>>,
    device_methods: Vec<DeviceMethods<'a>>,
}

impl<'a> ViewGenConfig<'a> {
    /// Creates a new `ViewGenConfig` from the given [`ConfigTypeDimLayout`], assigning it the desired methods.
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        let host_methods = vec![
            HostMethods::Extent(ExtentHostMethod::new(config)),
            HostMethods::Data(DataHostMethod::new(config)),
            HostMethods::GetView(GetViewHostMethod::new(config)),
            HostMethods::FromShape(FromShapeHostMethod::new(config)),
        ];
        let device_methods = vec![
            DeviceMethods::Extent(ExtentDeviceMethod::new(config)),
            DeviceMethods::Data(DataDeviceMethod::new(config)),
            DeviceMethods::GetView(GetViewDeviceMethod::new(config)),
            DeviceMethods::FromShape(FromShapeDeviceMethod::new(config)),
        ];
        ViewGenConfig {
            config,
            host_methods,
            device_methods,
        }
    }

    /// Returns a [`ToTokens`] config for generating CXX bridge function declarations.
    pub fn get_decls_config(&self) -> impl ToTokens {
        ViewDeclsConfig {
            host_methods_decls_config: MethodsHostDeclsConfig {
                host_methods: &self.host_methods,
            },
            device_methods_decls_config: MethodsDeviceDeclsConfig {
                device_methods: &self.device_methods,
            },
        }
    }

    /// Returns a [`ToTokens`] config for generating the Rust `impl View<T,D,L,M>` blocks.
    pub fn get_impl_config(&self) -> impl ToTokens {
        ViewImplConfig {
            config: self.config,
            host_methods_impl_config: MethodsHostRustImplConfig {
                host_methods: &self.host_methods,
            },
            device_methods_impl_config: MethodsDeviceRustImplConfig {
                device_methods: &self.device_methods,
            },
        }
    }

    /// Returns a [`ToString`] config for generating the C++ ViewHolder structs and functions.
    pub fn get_cpp_impl_config(&self) -> impl ToString {
        ViewCPPConfig {
            config: self.config,
            host_cpp_config: MethodsHostCPPConfig {
                host_methods: &self.host_methods,
            },
            device_cpp_config: MethodsDeviceCPPConfig {
                device_methods: &self.device_methods,
            },
        }
    }
}

/// Sub-config of `ViewGenConfig`
///
/// Generates CXX bridge function declarations for both host and device view methods, with strongly typed identifiers.
pub struct ViewDeclsConfig<'a> {
    host_methods_decls_config: MethodsHostDeclsConfig<'a>,
    device_methods_decls_config: MethodsDeviceDeclsConfig<'a>,
}

impl<'a> ToTokens for ViewDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_methods = &self.host_methods_decls_config;
        let device_methods = &self.device_methods_decls_config;

        tokens.append(Group::new(
            Delimiter::None,
            quote! {
                #host_methods
                #device_methods
            },
        ));
    }
}

/// Sub-config of `ViewDeclsConfig`
///
/// Generates CXX bridge function declarations for host view methods.
pub struct MethodsHostDeclsConfig<'a> {
    host_methods: &'a Vec<HostMethods<'a>>,
}

impl<'a> ToTokens for MethodsHostDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.host_methods {
            method.decl_to_tokens(tokens);
        }
    }
}

/// Sub-config of `ViewDeclsConfig`
///
/// Generates CXX bridge function declarations for device view methods.
pub struct MethodsDeviceDeclsConfig<'a> {
    device_methods: &'a Vec<DeviceMethods<'a>>,
}

impl<'a> ToTokens for MethodsDeviceDeclsConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.device_methods {
            method.decl_to_tokens(tokens);
        }
    }
}

/// Sub-config of `ViewGenConfig`
///
/// Generates the full Rust `impl View<T,D,L,M>` blocks, including `Index` impls and methods.
pub struct ViewImplConfig<'a> {
    config: &'a ConfigTypeDimLayout,
    host_methods_impl_config: MethodsHostRustImplConfig<'a>,
    device_methods_impl_config: MethodsDeviceRustImplConfig<'a>,
}

impl<'a> ToTokens for ViewImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let data_type: Type = self.config.get_data_type();
        let dim_ty: Type = syn::parse_str(&self.config.get_dimension_string()).unwrap();
        let layout: Type = syn::parse_str(&self.config.get_layout()).unwrap();
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();

        let host_extension = &self.config.get_host_extension();

        let fn_get_at_ident = format_ident!("get_at_{}", host_extension);
        let fn_get_at_args = &self.config.get_args_idents();
        let index_args = &self.config.get_args_types();

        let host_methods_implem = &self.host_methods_impl_config;
        let device_methods_implem = &self.device_methods_impl_config;

        tokens.append(Group::new(
            Delimiter::None,
            quote! {
                impl View<#data_type, #dim_ty, #layout, HostSpace> {
                    #host_methods_implem
                }

                #[allow(unused_parens)]
                impl Index<(#(#index_args),*)> for View<#data_type, #dim_ty, #layout, HostSpace> {
                    type Output = #data_type;

                    fn index(&self, (#(#fn_get_at_args),*): (#(#index_args),*)) -> &Self::Output {
                        match &self.view_holder {
                            ViewHolder::#host_view_holder_extension_ident(v) => unsafe {
                                #fn_get_at_ident(v.clone(), #(#fn_get_at_args),*)
                            },
                            _ => unreachable!(),
                        }
                    }
                }

                impl View<#data_type, #dim_ty, #layout, DeviceSpace> {
                    #device_methods_implem
                }
            },
        ));
    }
}

/// Sub-config of `ViewImplConfig`
///
/// Generates the Rust method implementations for `View<T,D,L,HostSpace>`.
pub struct MethodsHostRustImplConfig<'a> {
    host_methods: &'a Vec<HostMethods<'a>>,
}

impl<'a> ToTokens for MethodsHostRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.host_methods {
            method.impl_to_tokens(tokens);
        }
    }
}

/// Sub-config of `ViewImplConfig`
///
/// Generates the Rust method implementations for `View<T,D,L,DeviceSpace>`.
pub struct MethodsDeviceRustImplConfig<'a> {
    device_methods: &'a Vec<DeviceMethods<'a>>,
}

impl<'a> ToTokens for MethodsDeviceRustImplConfig<'a> {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        for method in self.device_methods {
            method.impl_to_tokens(tokens);
        }
    }
}

/// Sub-config of `ViewGenConfig`
///
/// Generates the C++ ViewHolder structs and associated free functions for a view configuration.
pub struct ViewCPPConfig<'a> {
    config: &'a ConfigTypeDimLayout,
    host_cpp_config: MethodsHostCPPConfig<'a>,
    device_cpp_config: MethodsDeviceCPPConfig<'a>,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for ViewCPPConfig<'a> {
    fn to_string(&self) -> String {
        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        let cpp_type = &self.config.get_cpp_type();
        let view_indexes_args = &self.config.get_view_indexes_args();
        let view_indexes = &self.config.get_view_indexes();
        let conditional_comma = &self.config.get_conditional_comma();

        let kokkos_host_view_ty_str = &self.config.get_kokkos_host_view_ty_str();
        let kokkos_device_view_ty_str = &self.config.get_kokkos_device_view_ty_str();

        let host_methods_cpp_impl = &self.host_cpp_config.to_string();
        let device_methods_cpp_impl = &self.device_cpp_config.to_string();

        format!(
"
struct ViewHolder_{host_extension} {{
    {kokkos_host_view_ty_str} view; 

    ViewHolder_{host_extension}({kokkos_host_view_ty_str} view) : view(view) {{}}

    {kokkos_host_view_ty_str} get_view() const {{
        return view;
    }}

    const {cpp_type}& at ({view_indexes_args}) const {{
        return view({view_indexes});
    }}

}};

const {cpp_type}& get_at_{host_extension}(std::shared_ptr<ViewHolder_{host_extension}> view{conditional_comma}{view_indexes_args}) {{
    return view->at({view_indexes});
}}

{host_methods_cpp_impl}

struct ViewHolder_{device_extension} {{
    {kokkos_device_view_ty_str} view; 

    ViewHolder_{device_extension}({kokkos_device_view_ty_str} view) : view(view) {{}}

    {kokkos_device_view_ty_str} get_view() const {{
        return view;
    }}

}};

{device_methods_cpp_impl}"
        )
    }
}

/// Sub-config of `ViewCPPConfig`
///
/// Generates C++ code for host view methods.
struct MethodsHostCPPConfig<'a> {
    host_methods: &'a Vec<HostMethods<'a>>,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for MethodsHostCPPConfig<'a> {
    fn to_string(&self) -> String {
        let mut res_string = String::new();
        for method in self.host_methods {
            res_string.push_str(method.cpp_impl_to_string().as_str());
        }
        res_string
    }
}

/// Sub-config of `ViewCPPConfig`
///
/// Generates C++ code for device view methods.
struct MethodsDeviceCPPConfig<'a> {
    device_methods: &'a Vec<DeviceMethods<'a>>,
}

#[allow(clippy::to_string_trait_impl)]
impl<'a> ToString for MethodsDeviceCPPConfig<'a> {
    fn to_string(&self) -> String {
        let mut res_string = String::new();
        for method in self.device_methods {
            res_string.push_str(method.cpp_impl_to_string().as_str());
        }
        res_string
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{Dimension, Layout, ViewDataType};

    #[test]
    fn decls_config_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let view_config = ViewGenConfig::new(&config);
        let decls_config = view_config.get_decls_config();
        let output = quote! { #decls_config }.to_string();
        assert_eq!(
            output,
            quote! {
                #[allow(dead_code)]
                unsafe fn extent_f64_Dim2_LayoutRight_HostSpace(
                    view: SharedPtr<ViewHolder_f64_Dim2_LayoutRight_HostSpace>,
                    dim: i32
                ) -> usize;
                #[allow(dead_code)]
                unsafe fn data_f64_Dim2_LayoutRight_HostSpace(
                    view: SharedPtr<ViewHolder_f64_Dim2_LayoutRight_HostSpace>
                ) -> *const f64;
                #[allow(dead_code)]
                unsafe fn create_view_f64_Dim2_LayoutRight_HostSpace(
                    dimensions: Vec<usize>,
                    s: &[f64]
                ) -> SharedPtr<ViewHolder_f64_Dim2_LayoutRight_HostSpace>;
                #[allow(dead_code)]
                unsafe fn extent_f64_Dim2_LayoutRight_DeviceSpace(
                    view: SharedPtr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace>,
                    dim: i32
                ) -> usize;
                #[allow(dead_code)]
                unsafe fn data_f64_Dim2_LayoutRight_DeviceSpace(
                    view: SharedPtr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace>
                ) -> *const f64;
                #[allow(dead_code)]
                unsafe fn create_view_f64_Dim2_LayoutRight_DeviceSpace(
                    dimensions: Vec<usize>,
                    s: &[f64]
                ) -> SharedPtr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace>;
            }
            .to_string()
        );
    }

    #[test]
    fn impl_config_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let view_config = ViewGenConfig::new(&config);
        let impl_config = view_config.get_impl_config();
        let output = quote! { #impl_config }.to_string();
        assert_eq!(
            output,
            quote! {
                impl View<f64, Dim2, LayoutRight, HostSpace> {
                    #[allow(dead_code)]
                    pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                        if dim < Dim2::NDIM {
                            match &self.view_holder {
                                ViewHolder::F64Dim2LayoutRightHostSpace(v) => Ok(unsafe {extent_f64_Dim2_LayoutRight_HostSpace(v.clone(), dim as i32)}),
                                    _ => unreachable!(),
                            }
                        } else {
                            Err("Extent dimension out of range.")
                        }
                    }
                    #[allow(dead_code)]
                    pub fn data(&self) -> *const f64 {
                        match &self.view_holder {
                            ViewHolder::F64Dim2LayoutRightHostSpace(v) => unsafe {
                                data_f64_Dim2_LayoutRight_HostSpace(v.clone())
                            },
                            _ => unreachable!(),
                        }
                    }
                    #[allow(dead_code)]
                    pub fn get_view(&self) -> SharedPtr<ViewHolder_f64_Dim2_LayoutRight_HostSpace> {
                        match &self.view_holder {
                            ViewHolder::F64Dim2LayoutRightHostSpace(v) => v.clone(),
                            _ => unreachable!(),
                        }
                    }
                    #[allow(dead_code)]
                    pub fn from_shape<U: Into<Dim2>>(shape: U, data: &[f64]) -> Self {
                        let dims: Dim2 = shape.into();
                        Self {
                            view_holder: ViewHolder::F64Dim2LayoutRightHostSpace(unsafe {
                                create_view_f64_Dim2_LayoutRight_HostSpace(dims.into(), data)
                            }),
                            _marker: PhantomData,
                        }
                    }
                }
                #[allow(unused_parens)]
                impl Index<(usize, usize)> for View<f64, Dim2, LayoutRight, HostSpace> {
                    type Output = f64;
                    fn index(&self, (i0, i1): (usize, usize)) -> &Self::Output {
                        match &self.view_holder {
                            ViewHolder::F64Dim2LayoutRightHostSpace(v) => unsafe {
                                get_at_f64_Dim2_LayoutRight_HostSpace(v.clone(), i0, i1)
                            },
                            _ => unreachable!(),
                        }
                    }
                }
                impl View<f64, Dim2, LayoutRight, DeviceSpace> {
                    #[allow(dead_code)]
                    pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                        if dim < Dim2::NDIM {
                            match &self.view_holder {
                                ViewHolder::F64Dim2LayoutRightDeviceSpace(v) => Ok(unsafe {
                                    extent_f64_Dim2_LayoutRight_DeviceSpace(v.clone(), dim as i32)
                                }),
                                _ => unreachable!(),
                            }
                        } else {
                            Err("Extent dimension out of range.")
                        }
                    }
                    #[allow(dead_code)]
                    pub fn data(&self) -> *const f64 {
                        match &self.view_holder {
                            ViewHolder::F64Dim2LayoutRightDeviceSpace(v) => unsafe {
                                data_f64_Dim2_LayoutRight_DeviceSpace(v.clone())
                            },
                            _ => unreachable!(),
                        }
                    }
                    #[allow(dead_code)]
                    pub fn get_view(&self) -> SharedPtr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace> {
                        match &self.view_holder {
                            ViewHolder::F64Dim2LayoutRightDeviceSpace(v) => v.clone(),
                            _ => unreachable!(),
                        }
                    }
                    #[allow(dead_code)]
                    pub fn from_shape<U: Into<Dim2>>(shape: U, data: &[f64]) -> Self {
                        let dims: Dim2 = shape.into();
                        Self {
                            view_holder: ViewHolder::F64Dim2LayoutRightDeviceSpace(unsafe {
                                create_view_f64_Dim2_LayoutRight_DeviceSpace(dims.into(), data)
                            }),
                            _marker: PhantomData,
                        }
                    }
                }
            }.to_string()
        );
    }

    #[test]
    fn cpp_config_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let view_config = ViewGenConfig::new(&config);
        let cpp = view_config.get_cpp_impl_config().to_string();
        assert_eq!(
            cpp,
"
struct ViewHolder_f64_Dim2_LayoutRight_HostSpace {
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> view; 

    ViewHolder_f64_Dim2_LayoutRight_HostSpace(Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> view) : view(view) {}

    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> get_view() const {
        return view;
    }

    const double& at (size_t i0,size_t i1) const {
        return view(i0,i1);
    }

};

const double& get_at_f64_Dim2_LayoutRight_HostSpace(std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_HostSpace> view, size_t i0,size_t i1) {
    return view->at(i0,i1);
}


size_t extent_f64_Dim2_LayoutRight_HostSpace(std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_HostSpace> view, int dim) {
    return view->get_view().extent(dim);
}

const double* data_f64_Dim2_LayoutRight_HostSpace(std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_HostSpace> view) {
    return view->get_view().data();
}

std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_HostSpace> create_view_f64_Dim2_LayoutRight_HostSpace(rust::Vec<size_t> dimensions, rust::Slice<const double> s) {
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> host_view(\"krokkos_view_f64_Dim2_LayoutRight_HostSpace\", dimensions[0],dimensions[1]);
    Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rust_view(s.data(), dimensions[0],dimensions[1]);
    Kokkos::deep_copy(host_view, rust_view);
    return std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_HostSpace>(new ViewHolder_f64_Dim2_LayoutRight_HostSpace(host_view));
}


struct ViewHolder_f64_Dim2_LayoutRight_DeviceSpace {
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace::memory_space> view; 

    ViewHolder_f64_Dim2_LayoutRight_DeviceSpace(Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace::memory_space> view) : view(view) {}

    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace::memory_space> get_view() const {
        return view;
    }

};


size_t extent_f64_Dim2_LayoutRight_DeviceSpace(std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace> view, int dim) {
    return view->get_view().extent(dim);
}

const double* data_f64_Dim2_LayoutRight_DeviceSpace(std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace> view) {
    return view->get_view().data();
}

std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace> create_view_f64_Dim2_LayoutRight_DeviceSpace(rust::Vec<size_t> dimensions, rust::Slice<const double> s) {
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace::memory_space> device_view(\"krokkos_view_f64_Dim2_LayoutRight_DeviceSpace\", dimensions[0],dimensions[1]);
    Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rust_view(s.data(), dimensions[0],dimensions[1]);
    Kokkos::deep_copy(device_view, rust_view);
    return std::shared_ptr<ViewHolder_f64_Dim2_LayoutRight_DeviceSpace>(new ViewHolder_f64_Dim2_LayoutRight_DeviceSpace(device_view));
}
"
        );
    }
}
