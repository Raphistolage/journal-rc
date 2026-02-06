use crate::parser::{Dimension, Layout, ToCppTypeStr, ViewDataType};
use proc_macro2::{Delimiter, Group, TokenStream};
use quote::{ToTokens, TokenStreamExt, format_ident, quote};
use syn::{Ident, Type};

pub struct ViewConfig {
    pub types_config: ViewHolderTypesConfig,
    pub enum_config: ViewEnumConfig,
    pub decls_config: ViewFuncDeclsConfig,
    pub impls_config: ViewImplConfig,
    pub cpp_config: ViewCPPConfig,
}

impl ViewConfig {
    pub fn new(data_type: &ViewDataType, dimension: &Dimension, layout: &Layout) -> Self {
        let raw_extension = format!(
            "{}_{}_{}",
            data_type.to_string(),
            dimension.to_string(),
            layout.to_string()
        );
        let raw_view_holder_extension = format!(
            "{}{}{}",
            data_type.to_string().to_uppercase(),
            dimension.to_string(),
            layout.to_string()
        );
        let host_extension = format!("{}_HostSpace", raw_extension);
        let device_extension = format!("{}_DeviceSpace", raw_extension);

        let host_view_holder_extension_ident =
            format_ident!("{}HostSpace", raw_view_holder_extension);
        let host_view_holder_ident = format_ident!("ViewHolder_{}", &host_extension);

        let device_view_holder_extension_ident =
            format_ident!("{}DeviceSpace", raw_view_holder_extension);
        let device_view_holder_ident = format_ident!("ViewHolder_{}", &device_extension);

        let fn_create_host_ident = format_ident!("create_view_{}", host_extension);
        let fn_create_device_ident = format_ident!("create_view_{}", device_extension);
        let fn_get_at_ident = format_ident!("get_at_{}", host_extension);
        let fn_extent_host_ident = format_ident!("extent_{}", host_extension);
        let fn_extent_device_ident = format_ident!("extent_{}", device_extension);
        let fn_data_host_ident = format_ident!("data_{}", host_extension);
        let fn_data_device_ident = format_ident!("data_{}", device_extension);

        let cpp_type = data_type.cpp_type();
        let data_type: Ident = syn::parse_str(&data_type.to_string()).unwrap();
        let layout: Ident = syn::parse_str(&layout.to_string()).unwrap();

        let dim = dimension.into();

        let fn_get_at_args = (0..dim)
            .map(|i| format_ident!("i{i}"))
            .collect::<Vec<Ident>>();

        ViewConfig {
            types_config: ViewHolderTypesConfig {
                host_view_holder_ident: host_view_holder_ident.clone(),
                device_view_holder_ident: device_view_holder_ident.clone(),
            },
            enum_config: ViewEnumConfig {
                host_view_holder_ident: host_view_holder_ident.clone(),
                device_view_holder_ident: device_view_holder_ident.clone(),
                host_view_holder_extension_ident: host_view_holder_extension_ident.clone(),
                device_view_holder_extension_ident: device_view_holder_extension_ident.clone(),
            },
            decls_config: ViewFuncDeclsConfig {
                data_type: data_type.clone(),
                host_view_holder_ident: host_view_holder_ident.clone(),
                device_view_holder_ident: device_view_holder_ident.clone(),
                fn_create_host_ident: fn_create_host_ident.clone(),
                fn_create_device_ident: fn_create_device_ident.clone(),
                fn_get_at_ident: fn_get_at_ident.clone(),
                fn_extent_host_ident: fn_extent_host_ident.clone(),
                fn_extent_device_ident: fn_extent_device_ident.clone(),
                fn_data_host_ident: fn_data_host_ident.clone(),
                fn_data_device_ident: fn_data_device_ident.clone(),
                fn_get_at_args: fn_get_at_args.clone(),
            },
            impls_config: ViewImplConfig {
                data_type,
                dim,
                layout: layout.clone(),
                host_view_holder_ident,
                device_view_holder_ident,
                host_view_holder_extension_ident,
                device_view_holder_extension_ident,
                fn_create_host_ident,
                fn_create_device_ident,
                fn_get_at_ident,
                fn_extent_host_ident,
                fn_extent_device_ident,
                fn_data_host_ident,
                fn_data_device_ident,
                fn_get_at_args,
            },
            cpp_config: ViewCPPConfig {
                cpp_type,
                dim,
                layout_string: layout.to_string(),
                host_extension,
                device_extension,
            },
        }
    }
}

pub struct ViewHolderTypesConfig {
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
}

impl ToTokens for ViewHolderTypesConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.host_view_holder_ident;
        let device_view_holder_ident = &self.device_view_holder_ident;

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
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
    pub host_view_holder_extension_ident: Ident,
    pub device_view_holder_extension_ident: Ident,
}

impl ToTokens for ViewEnumConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let host_view_holder_ident = &self.host_view_holder_ident;
        let device_view_holder_ident = &self.device_view_holder_ident;
        let host_view_holder_extension_ident = &self.host_view_holder_extension_ident;
        let device_view_holder_extension_ident = &self.device_view_holder_extension_ident;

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
    pub data_type: Ident,
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
    pub fn_create_host_ident: Ident,
    pub fn_create_device_ident: Ident,
    pub fn_get_at_ident: Ident,
    pub fn_extent_host_ident: Ident,
    pub fn_extent_device_ident: Ident,
    pub fn_data_host_ident: Ident,
    pub fn_data_device_ident: Ident,
    pub fn_get_at_args: Vec<Ident>,
}

impl ToTokens for ViewFuncDeclsConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let data_type = &self.data_type;
        let host_view_holder_ident = &self.host_view_holder_ident;
        let device_view_holder_ident = &self.device_view_holder_ident;

        let fn_create_host_ident = &self.fn_create_host_ident;
        let fn_create_device_ident = &self.fn_create_device_ident;
        let fn_get_at_ident = &self.fn_get_at_ident;
        let fn_extent_host_ident = &self.fn_extent_host_ident;
        let fn_extent_device_ident = &self.fn_extent_device_ident;
        let fn_data_host_ident = &self.fn_data_host_ident;
        let fn_data_device_ident = &self.fn_data_device_ident;

        let fn_get_at_args = &self.fn_get_at_args;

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
    pub data_type: Ident,
    pub dim: usize,
    pub layout: Ident,
    pub host_view_holder_ident: Ident,
    pub device_view_holder_ident: Ident,
    pub host_view_holder_extension_ident: Ident,
    pub device_view_holder_extension_ident: Ident,
    pub fn_create_host_ident: Ident,
    pub fn_create_device_ident: Ident,
    pub fn_get_at_ident: Ident,
    pub fn_extent_host_ident: Ident,
    pub fn_extent_device_ident: Ident,
    pub fn_data_host_ident: Ident,
    pub fn_data_device_ident: Ident,
    pub fn_get_at_args: Vec<Ident>,
}

impl ToTokens for ViewImplConfig {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        let data_type = &self.data_type;
        let dim_ty: Type = syn::parse_str(&format!("Dim{}", self.dim)).unwrap();
        let layout = &self.layout;
        let host_view_holder_ident = &self.host_view_holder_ident;
        let device_view_holder_ident = &self.device_view_holder_ident;
        let host_view_holder_extension_ident = &self.host_view_holder_extension_ident;
        let device_view_holder_extension_ident = &self.device_view_holder_extension_ident;

        let fn_create_host_ident = &self.fn_create_host_ident;
        let fn_create_device_ident = &self.fn_create_device_ident;
        let fn_get_at_ident = &self.fn_get_at_ident;
        let fn_extent_host_ident = &self.fn_extent_host_ident;
        let fn_extent_device_ident = &self.fn_extent_device_ident;
        let fn_data_host_ident = &self.fn_data_host_ident;
        let fn_data_device_ident = &self.fn_data_device_ident;

        let fn_get_at_args = &self.fn_get_at_args;

        let usize_ty: Type = syn::parse_str("usize").unwrap();
        let index_args = (0..self.dim).map(|_| &usize_ty).collect::<Vec<&Type>>();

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
    pub cpp_type: String,
    pub dim: usize,
    pub layout_string: String,
    pub host_extension: String,
    pub device_extension: String,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for ViewCPPConfig {
    fn to_string(&self) -> String {
        let cpp_type = &self.cpp_type;
        let kokkos_dim_stars: String = '*'.to_string().repeat(self.dim);
        let layout_string = &self.layout_string;
        let host_extension = &self.host_extension;
        let device_extension = &self.device_extension;

        let mut at_view_index_args = (0..self.dim)
            .map(|i| format!("size_t i{},", i))
            .collect::<String>();
        at_view_index_args.pop();

        let mut at_view_index = (0..self.dim)
            .map(|i| format!("i{},", i))
            .collect::<String>();
        at_view_index.pop();

        let mut create_view_dims_args = (0..self.dim)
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
