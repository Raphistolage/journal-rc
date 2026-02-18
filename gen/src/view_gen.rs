use crate::{
    config::ConfigTypeDimLayout,
    method_data::{DataDeviceMethod, DataHostMethod},
    method_extent::{ExtentDeviceMethod, ExtentHostMethod},
    method_trait::{DeviceMethods, HostMethods},
};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::Type;

// Core structure giving acces to the different parts of the view's implementation generator through it's methods in it's implementation.
pub struct ViewGenConfig<'a> {
    config: &'a ConfigTypeDimLayout,
    host_methods: Vec<HostMethods<'a>>,
    device_methods: Vec<DeviceMethods<'a>>,
}

impl<'a> ViewGenConfig<'a> {
    pub fn new(config: &'a ConfigTypeDimLayout) -> Self {
        let host_methods = vec![
            HostMethods::Extent(ExtentHostMethod::new(config)),
            HostMethods::Data(DataHostMethod::new(config)),
        ];
        let device_methods = vec![
            DeviceMethods::Extent(ExtentDeviceMethod::new(config)),
            DeviceMethods::Data(DataDeviceMethod::new(config)),
        ];
        ViewGenConfig {
            config,
            host_methods,
            device_methods,
        }
    }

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

// Sub-config of the ViewGenConfig, handling the generation of the declarations of the functions called by the view's methods,
// inside the generated Cxx bridge, with strongly typed identifiers.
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

// Sub-sub-config of the ViewGenConfig, handling the generation of the declarations of the functions called by the HOST-view's methods,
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

// Sub-sub-config of the ViewGenConfig, handling the generation of the declarations of the functions called by the DEVICE-view's methods,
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

// Sub-config of the ViewGenConfig, handling the generation of the whole Rust implementation of the user-accessible View<T,D,L,M> structure.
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
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        let fn_create_host_ident = format_ident!("create_view_{}", host_extension);
        let fn_create_device_ident = format_ident!("create_view_{}", device_extension);
        let fn_get_at_ident = format_ident!("get_at_{}", host_extension);
        let fn_get_at_args = &self.config.get_args_idents();
        let index_args = &self.config.get_args_types();

        let host_methods_implem = &self.host_methods_impl_config;
        let device_methods_implem = &self.device_methods_impl_config;

        tokens.append(Group::new(Delimiter::None, quote! {
            impl View<#data_type, #dim_ty, #layout, HostSpace> {
                #[allow(dead_code)]
                pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                    let dims: #dim_ty = shape.into();
                    Self{
                        view_holder: ViewHolder::#host_view_holder_extension_ident(unsafe {#fn_create_host_ident(dims.into(), data)}),
                        _marker: PhantomData,
                    }
                }

                #[allow(dead_code)]
                pub fn get_view(&self) -> *const #host_view_holder_ident {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }
                #host_methods_implem
            }

            #[allow(unused_parens)]
            impl Index<(#(#index_args),*)> for View<#data_type, #dim_ty, #layout, HostSpace> {
                type Output = #data_type;

                fn index(&self, (#(#fn_get_at_args),*): (#(#index_args),*)) -> &Self::Output {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => unsafe {
                            #fn_get_at_ident(v as *const _, #(#fn_get_at_args),*)
                        },
                        _ => unreachable!(),
                    }
                }
            }

            impl View<#data_type, #dim_ty, #layout, DeviceSpace> {
                #[allow(dead_code)]
                pub fn from_shape<U: Into<#dim_ty>>(shape: U, data: &[#data_type]) -> Self {
                    let dims: #dim_ty = shape.into();
                    Self{
                        view_holder: ViewHolder::#device_view_holder_extension_ident(unsafe {#fn_create_device_ident(dims.into(), data)}),
                        _marker: PhantomData,
                    }
                }

                #[allow(dead_code)]
                pub fn get_view(&self) -> *const #device_view_holder_ident {
                    match self.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }

                #device_methods_implem
            }
        }));
    }
}

// Sub-sub-config of ViewGenConfig, handling the generation of the Rust implementations of the methods for the user-accessible View<T,D,L,HostSpace> structure.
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

// Sub-sub-config of ViewGenConfig, handling the generation of the Rust implementations of the methods for the user-accessible View<T,D,L,DeviceSpace> structure.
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

// Sub-config of ViewGenConfig, handling the generation of the C++ implementations of the structures, functions and methods used by the user-accessible View<T,D,L,M>.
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
        let dimensions_args = &self.config.get_dimensions_args();

        let kokkos_host_view_ty_str = &self.config.get_kokkos_host_view_ty_str();
        let kokkos_device_view_ty_str = &self.config.get_kokkos_device_view_ty_str();
        let kokkos_view_unmanaged_ty_str = &self.config.get_kokkos_host_view_unmanaged_ty_str();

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

ViewHolder_{host_extension}* create_view_{host_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_host_view_ty_str} host_view(\"krokkos_view_{host_extension}\", {dimensions_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(), {dimensions_args});
    Kokkos::deep_copy(host_view, rust_view);
    return new ViewHolder_{host_extension}(host_view);
}}

const {cpp_type}& get_at_{host_extension}(const ViewHolder_{host_extension}* view, {view_indexes_args}) {{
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

ViewHolder_{device_extension}* create_view_{device_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_device_view_ty_str} device_view(\"krokkos_view_{device_extension}\", {dimensions_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(), {dimensions_args});
    Kokkos::deep_copy(device_view, rust_view);
    return new ViewHolder_{device_extension}(device_view);
}}

{device_methods_cpp_impl}
"
        )
    }
}

// Sub-sub-config of ViewGenConfig, handling the generation of the Rust HOST-view's methods associated C++ functions.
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

// Sub-sub-config of ViewGenConfig, handling the generation of the Rust DEVICE-view's methods associated C++ functions.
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
