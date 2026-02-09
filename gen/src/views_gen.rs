use crate::{
    config::Config,
    parser::{Dimension, Layout, ViewDataType},
};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::Type;

pub struct ViewConfig {
    pub types_config: ViewHolderTypesConfig,
    pub enum_config: ViewEnumConfig,
    pub decls_config: ViewFuncDeclsConfig,
    pub impls_config: ViewImplConfig,
    pub cpp_config: ViewCPPConfig,
}

impl ViewConfig {
    pub fn new(data_type: ViewDataType, dimension: Dimension, layout: Layout) -> Self {
        let config = Config::new(data_type, dimension, layout);

        ViewConfig {
            types_config: ViewHolderTypesConfig { config },
            enum_config: ViewEnumConfig { config },
            decls_config: ViewFuncDeclsConfig { config },
            impls_config: ViewImplConfig { config },
            cpp_config: ViewCPPConfig { config },
        }
    }
}

pub struct ViewHolderTypesConfig {
    config: Config,
}

impl ToTokens for ViewHolderTypesConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();

        tokens.append(Group::new(
            Delimiter::None,
            quote! {
                #[allow(dead_code)]
                type #host_view_holder_ident;
                #[allow(dead_code)]
                type #device_view_holder_ident;
            },
        ));
    }
}

pub struct ViewEnumConfig {
    config: Config,
}

impl ToTokens for ViewEnumConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();
        let host_view_holder_extension_ident = &self.config.get_host_view_holder_ext_ident();
        let device_view_holder_extension_ident = &self.config.get_device_view_holder_ext_ident();

        tokens.append(Group::new(
            Delimiter::None,
            quote! {
                #host_view_holder_extension_ident(*mut #host_view_holder_ident),
                #device_view_holder_extension_ident(*mut #device_view_holder_ident)
            },
        ));
    }
}

pub struct ViewFuncDeclsConfig {
    config: Config,
}

impl ToTokens for ViewFuncDeclsConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let data_type: Type = syn::parse_str(&self.config.get_data_type()).unwrap();
        let host_view_holder_ident = &self.config.get_host_view_holder_ident();
        let device_view_holder_ident = &self.config.get_device_view_holder_ident();

        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        let fn_create_host_ident = format_ident!("create_view_{}", host_extension);
        let fn_create_device_ident = format_ident!("create_view_{}", device_extension);
        let fn_get_at_ident = format_ident!("get_at_{}", host_extension);
        let fn_extent_host_ident = format_ident!("extent_{}", host_extension);
        let fn_extent_device_ident = format_ident!("extent_{}", device_extension);
        let fn_data_host_ident = format_ident!("data_{}", host_extension);
        let fn_data_device_ident = format_ident!("data_{}", device_extension);

        let fn_get_at_args = &self.config.get_args_idents();

        tokens.append(Group::new(Delimiter::None, quote! {
            #[allow(dead_code)]
            unsafe fn #fn_create_host_ident(dimensions: Vec<usize>,s: &[#data_type]) -> *mut #host_view_holder_ident;
            #[allow(dead_code)]
            unsafe fn #fn_create_device_ident(dimensions: Vec<usize>,s: &[#data_type]) -> *mut #device_view_holder_ident;
            #[allow(dead_code)]
            unsafe fn #fn_get_at_ident<'a>(view: *const #host_view_holder_ident, #(#fn_get_at_args: usize),*) -> &'a #data_type;
            #[allow(dead_code)]
            unsafe fn #fn_extent_host_ident(view: *const #host_view_holder_ident, dim: i32) -> usize;
            #[allow(dead_code)]
            unsafe fn #fn_extent_device_ident(view: *const #device_view_holder_ident, dim: i32) -> usize;
            #[allow(dead_code)]
            unsafe fn #fn_data_host_ident(view: *const #host_view_holder_ident) -> *const #data_type;
            #[allow(dead_code)]
            unsafe fn #fn_data_device_ident(view: *const #device_view_holder_ident) -> *const #data_type;
        }));
    }
}

pub struct ViewImplConfig {
    config: Config,
}

impl ToTokens for ViewImplConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let data_type: Type = syn::parse_str(&self.config.get_data_type()).unwrap();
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
        let fn_extent_host_ident = format_ident!("extent_{}", host_extension);
        let fn_extent_device_ident = format_ident!("extent_{}", device_extension);
        let fn_data_host_ident = format_ident!("data_{}", host_extension);
        let fn_data_device_ident = format_ident!("data_{}", device_extension);

        let fn_get_at_args = &self.config.get_args_idents();
        let index_args = &self.config.get_args_types();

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
                #[allow(dead_code)]
                pub fn data(&self) -> *const #data_type {
                    match self.view_holder {
                        ViewHolder::#host_view_holder_extension_ident(v) => unsafe {#fn_data_host_ident(v as *const _)},
                        _ => unreachable!(),
                    }
                }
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

                #[allow(dead_code)]
                pub fn data(&self) -> *const #data_type {
                    match self.view_holder {
                        ViewHolder::#device_view_holder_extension_ident(v) => unsafe {#fn_data_device_ident(v as *const _)},
                        _ => unreachable!(),
                    }
                }
            }
        }));
    }
}

pub struct ViewCPPConfig {
    config: Config,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for ViewCPPConfig {
    fn to_string(&self) -> String {
        let cpp_type = &self.config.get_cpp_type();
        let dim_u8 = self.config.get_dim_u8();
        let kokkos_dim_stars: String = '*'.to_string().repeat(dim_u8 as usize);
        let layout_string = &self.config.get_layout();
        let host_extension = &self.config.get_host_extension();
        let device_extension = &self.config.get_device_extension();

        let mut at_view_index_args = (0..dim_u8)
            .map(|i| format!("size_t i{},", i))
            .collect::<String>();
        at_view_index_args.pop();

        let mut at_view_index = (0..dim_u8).map(|i| format!("i{},", i)).collect::<String>();
        at_view_index.pop();

        let mut create_view_dims_args = (0..dim_u8)
            .map(|i| format!("dimensions[{}],", i))
            .collect::<String>();
        create_view_dims_args.pop();

        let kokkos_host_view_ty_str = format!(
            "Kokkos::View<{}{}, Kokkos::{}, Kokkos::HostSpace>",
            cpp_type, kokkos_dim_stars, layout_string,
        );
        let kokkos_device_view_ty_str = format!(
            "Kokkos::View<{}{}, Kokkos::{}, Kokkos::DefaultExecutionSpace::memory_space>",
            cpp_type, kokkos_dim_stars, layout_string,
        );
        let kokkos_view_unmanaged_ty_str = format!(
            "Kokkos::View<const {}{}, Kokkos::{}, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>",
            cpp_type, kokkos_dim_stars, layout_string,
        );

        format!(
            "
struct ViewHolder_{host_extension} {{
    {kokkos_host_view_ty_str} view; 

    ViewHolder_{host_extension}({kokkos_host_view_ty_str} view) : view(view) {{}}

    {kokkos_host_view_ty_str} get_view() const {{
        return view;
    }}

    const {cpp_type}& at ({at_view_index_args}) const {{
        return view({at_view_index});
    }}

}};

ViewHolder_{host_extension}* create_view_{host_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_host_view_ty_str} host_view(\"krokkos_view_{host_extension}\", {create_view_dims_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(), {create_view_dims_args});
    Kokkos::deep_copy(host_view, rust_view);
    return new ViewHolder_{host_extension}(host_view);
}}

const {cpp_type}& get_at_{host_extension}(const ViewHolder_{host_extension}* view, {at_view_index_args}) {{
    return view->at({at_view_index});
}}

size_t extent_{host_extension}(const ViewHolder_{host_extension}* view, int dim) {{
    return view->get_view().extent(dim);
}}

const {cpp_type}* data_{host_extension}(const ViewHolder_{host_extension}* view) {{
    return view->get_view().data();
}}

struct ViewHolder_{device_extension} {{
    {kokkos_device_view_ty_str} view; 

    ViewHolder_{device_extension}({kokkos_device_view_ty_str} view) : view(view) {{}}

    {kokkos_device_view_ty_str} get_view() const {{
        return view;
    }}

}};

ViewHolder_{device_extension}* create_view_{device_extension}(rust::Vec<size_t> dimensions, rust::Slice<const {cpp_type}> s) {{
    {kokkos_device_view_ty_str} device_view(\"krokkos_view_{device_extension}\", {create_view_dims_args});
    {kokkos_view_unmanaged_ty_str} rust_view(s.data(), {create_view_dims_args});
    Kokkos::deep_copy(device_view, rust_view);
    return new ViewHolder_{device_extension}(device_view);
}}

size_t extent_{device_extension}(const ViewHolder_{device_extension}* view, int dim) {{
    return view->get_view().extent(dim);
}}

const {cpp_type}* data_{device_extension}(const ViewHolder_{device_extension}* view) {{
    return view->get_view().data();
}}
            "
        )
    }
}
