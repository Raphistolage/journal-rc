use proc_macro2::TokenStream;
use quote::{ToTokens, quote};

use crate::{
    method_create_view::{FromShapeDeviceMethod, FromShapeHostMethod},
    method_data::{DataDeviceMethod, DataHostMethod},
    method_extent::{ExtentDeviceMethod, ExtentHostMethod},
    method_get_view::{GetViewDeviceMethod, GetViewHostMethod},
};

// Trait responsible for the View's methods generation. The three parts are to be used in different quote! and String generation :
// - get_method_rust_impl_config returns a struct implementing ToTokens, to be used in the functions declarations inside the generated Cxx bridge
// - get_method_decl_config returns a struct implementing ToTokens, to be used in the user exposed function, inside the match over the ViewHolder type.
// - get_cpp_config returns a struct implementing ToString, to be used for producing a String corresponding to the C++ implementation of the method.
pub trait MethodBridgeGenerator {
    fn get_method_rust_impl_config(&self) -> impl ToTokens;
    fn get_method_decl_config(&self) -> impl ToTokens;
    fn get_cpp_config(&self) -> impl ToString;
}

// An enum to represent any of the methods of the View<T,D,L,HostSpace>. Used to store the Methods structs inside a vector.
pub enum HostMethods<'a> {
    Extent(ExtentHostMethod<'a>),
    Data(DataHostMethod<'a>),
    GetView(GetViewHostMethod<'a>),
    FromShape(FromShapeHostMethod<'a>),
}

impl<'a> HostMethods<'a> {
    // Access method to reach the ToTokens impl of the underlying MethodDeclConfig stored in the enum's instantiation.
    pub fn decl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
            Self::Data(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
            Self::GetView(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
            Self::FromShape(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
        }
    }

    // Access method to reach the ToTokens impl of the underlying MethodImplConfig stored in the enum's instantiation.
    pub fn impl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
            Self::Data(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
            Self::GetView(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
            Self::FromShape(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
        }
    }

    // Access method to reach the ToString impl of the underlying MethodCppConfig stored in the enum's instantiation.
    pub fn cpp_impl_to_string(&self) -> String {
        match self {
            Self::Extent(m) => m.get_cpp_config().to_string(),
            Self::Data(m) => m.get_cpp_config().to_string(),
            Self::GetView(m) => m.get_cpp_config().to_string(),
            Self::FromShape(m) => m.get_cpp_config().to_string(),
        }
    }
}

// An enum to represent any of the methods of the View<T,D,L,DeviceSpace>. Used to store the Methods structs inside a vector.
pub enum DeviceMethods<'a> {
    Extent(ExtentDeviceMethod<'a>),
    Data(DataDeviceMethod<'a>),
    GetView(GetViewDeviceMethod<'a>),
    FromShape(FromShapeDeviceMethod<'a>),
}

impl<'a> DeviceMethods<'a> {
    // Access method to reach the ToTokens impl of the underlying MethodDeclConfig stored in the enum's instantiation.
    pub fn decl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
            Self::Data(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
            Self::GetView(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
            Self::FromShape(m) => {
                let stream = m.get_method_decl_config();
                tokens.extend(quote! {#stream});
            }
        }
    }

    // Access method to reach the ToTokens impl of the underlying MethodImplConfig stored in the enum's instantiation.
    pub fn impl_to_tokens(&self, tokens: &mut TokenStream) {
        match self {
            Self::Extent(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
            Self::Data(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
            Self::GetView(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
            Self::FromShape(m) => {
                let stream = m.get_method_rust_impl_config();
                tokens.extend(quote! {#stream});
            }
        }
    }

    // Access method to reach the ToString impl of the underlying MethodCppConfig stored in the enum's instantiation.
    pub fn cpp_impl_to_string(&self) -> String {
        match self {
            Self::Extent(m) => m.get_cpp_config().to_string(),
            Self::Data(m) => m.get_cpp_config().to_string(),
            Self::GetView(m) => m.get_cpp_config().to_string(),
            Self::FromShape(m) => m.get_cpp_config().to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ConfigTypeDimLayout;
    use crate::parser::{Dimension, Layout, ViewDataType};

    #[test]
    fn host_decl_to_tokens_extent_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::Extent(ExtentHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote! {
            #[allow(dead_code)]
            unsafe fn extent_f64_Dim2_LayoutRight_HostSpace(view: *const ViewHolder_f64_Dim2_LayoutRight_HostSpace, dim: i32) -> usize;
       }.to_string())
    }

    #[test]
    fn host_decl_to_tokens_data_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::Data(DataHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote! {
            #[allow(dead_code)]
            unsafe fn data_f64_Dim2_LayoutRight_HostSpace(view: *const ViewHolder_f64_Dim2_LayoutRight_HostSpace) -> *const f64;
       }.to_string())
    }

    #[test]
    fn host_decl_to_tokens_get_view_test() {
        // GetView has no bridge declarations (pure Rust)
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::GetView(GetViewHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert!(tokens.to_string().is_empty());
    }

    #[test]
    fn host_decl_to_tokens_from_shape_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::FromShape(FromShapeHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote!{
            #[allow(dead_code)]
            unsafe fn create_view_f64_Dim2_LayoutRight_HostSpace(dimensions: Vec<usize>,s: &[f64]) -> *mut ViewHolder_f64_Dim2_LayoutRight_HostSpace;
        }.to_string());
    }

    #[test]
    fn host_impl_to_tokens_extent_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::Extent(ExtentHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote! {
            #[allow(dead_code)]
            pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                if dim < Dim2::NDIM {
                    match self.view_holder {
                        ViewHolder::F64Dim2LayoutRightHostSpace(v) => Ok(unsafe {extent_f64_Dim2_LayoutRight_HostSpace(v as *const _, dim as i32)}),
                            _ => unreachable!(),
                    }
                } else {
                    Err("Extent dimension out of range.")
                }
            }
        }.to_string());
    }

    #[test]
    fn host_impl_to_tokens_data_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::Data(DataHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(
            tokens.to_string(),
            quote! {
                #[allow(dead_code)]
                pub fn data(&self) -> *const f64 {
                    match self.view_holder {
                        ViewHolder::F64Dim2LayoutRightHostSpace(v) => unsafe {
                            data_f64_Dim2_LayoutRight_HostSpace(v as *const _)
                        },
                        _ => unreachable!(),
                    }
                }
            }
            .to_string()
        );
    }

    #[test]
    fn host_impl_to_tokens_get_view_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::GetView(GetViewHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(
            tokens.to_string(),
            quote! {
                #[allow(dead_code)]
                pub fn get_view(&self) -> *const ViewHolder_f64_Dim2_LayoutRight_HostSpace {
                    match self.view_holder {
                        ViewHolder::F64Dim2LayoutRightHostSpace(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }
            }
            .to_string()
        )
    }

    #[test]
    fn host_impl_to_tokens_from_shape_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::FromShape(FromShapeHostMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(
            tokens.to_string(),
            quote! {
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
            .to_string()
        )
    }

    #[test]
    fn host_cpp_impl_extent_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::Extent(ExtentHostMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
size_t extent_f64_Dim2_LayoutRight_HostSpace(const ViewHolder_f64_Dim2_LayoutRight_HostSpace* view, int dim) {
    return view->get_view().extent(dim);
}
"
        )
    }

    #[test]
    fn host_cpp_impl_data_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::Data(DataHostMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
const double* data_f64_Dim2_LayoutRight_HostSpace(const ViewHolder_f64_Dim2_LayoutRight_HostSpace* view) {
    return view->get_view().data();
}
"
        )
    }

    #[test]
    fn host_cpp_impl_get_view_is_empty() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::GetView(GetViewHostMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp, "")
    }

    #[test]
    fn host_cpp_impl_from_shape_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = HostMethods::FromShape(FromShapeHostMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
ViewHolder_f64_Dim2_LayoutRight_HostSpace* create_view_f64_Dim2_LayoutRight_HostSpace(rust::Vec<size_t> dimensions, rust::Slice<const double> s) {
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace> host_view(\"krokkos_view_f64_Dim2_LayoutRight_HostSpace\", dimensions[0],dimensions[1]);
    Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rust_view(s.data(), dimensions[0],dimensions[1]);
    Kokkos::deep_copy(host_view, rust_view);
    return new ViewHolder_f64_Dim2_LayoutRight_HostSpace(host_view);
}
"
        )
    }

    #[test]
    fn host_cpp_impl_from_shape_dim0_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim0, Layout::LayoutRight);
        let m = HostMethods::FromShape(FromShapeHostMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
ViewHolder_f64_Dim0_LayoutRight_HostSpace* create_view_f64_Dim0_LayoutRight_HostSpace(rust::Vec<size_t> dimensions, rust::Slice<const double> s) {
    Kokkos::View<double, Kokkos::LayoutRight, Kokkos::HostSpace> host_view(\"krokkos_view_f64_Dim0_LayoutRight_HostSpace\");
    Kokkos::View<const double, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rust_view(s.data());
    Kokkos::deep_copy(host_view, rust_view);
    return new ViewHolder_f64_Dim0_LayoutRight_HostSpace(host_view);
}
"
        )
    }
    #[test]
    fn device_decl_to_tokens_extent_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::Extent(ExtentDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote! {
            #[allow(dead_code)]
            unsafe fn extent_f64_Dim2_LayoutRight_DeviceSpace(view: *const ViewHolder_f64_Dim2_LayoutRight_DeviceSpace, dim: i32) -> usize;
       }.to_string())
    }

    #[test]
    fn device_decl_to_tokens_data_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::Data(DataDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote! {
            #[allow(dead_code)]
            unsafe fn data_f64_Dim2_LayoutRight_DeviceSpace(view: *const ViewHolder_f64_Dim2_LayoutRight_DeviceSpace) -> *const f64;
       }.to_string())
    }

    #[test]
    fn device_decl_to_tokens_get_view_test() {
        // GetView has no bridge declarations (pure Rust)
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::GetView(GetViewDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert!(tokens.to_string().is_empty());
    }

    #[test]
    fn device_decl_to_tokens_from_shape_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::FromShape(FromShapeDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.decl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote!{
            #[allow(dead_code)]
            unsafe fn create_view_f64_Dim2_LayoutRight_DeviceSpace(dimensions: Vec<usize>,s: &[f64]) -> *mut ViewHolder_f64_Dim2_LayoutRight_DeviceSpace;
        }.to_string());
    }

    #[test]
    fn device_impl_to_tokens_extent_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::Extent(ExtentDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(tokens.to_string(), quote! {
            #[allow(dead_code)]
            pub fn extent(&self, dim: u8) -> Result<usize, &str> {
                if dim < Dim2::NDIM {
                    match self.view_holder {
                        ViewHolder::F64Dim2LayoutRightDeviceSpace(v) => Ok(unsafe {extent_f64_Dim2_LayoutRight_DeviceSpace(v as *const _, dim as i32)}),
                            _ => unreachable!(),
                    }
                } else {
                    Err("Extent dimension out of range.")
                }
            }
        }.to_string());
    }

    #[test]
    fn device_impl_to_tokens_data_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::Data(DataDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(
            tokens.to_string(),
            quote! {
                #[allow(dead_code)]
                pub fn data(&self) -> *const f64 {
                    match self.view_holder {
                        ViewHolder::F64Dim2LayoutRightDeviceSpace(v) => unsafe {
                            data_f64_Dim2_LayoutRight_DeviceSpace(v as *const _)
                        },
                        _ => unreachable!(),
                    }
                }
            }
            .to_string()
        );
    }

    #[test]
    fn device_impl_to_tokens_get_view_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::GetView(GetViewDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(
            tokens.to_string(),
            quote! {
                #[allow(dead_code)]
                pub fn get_view(&self) -> *const ViewHolder_f64_Dim2_LayoutRight_DeviceSpace {
                    match self.view_holder {
                        ViewHolder::F64Dim2LayoutRightDeviceSpace(v) => v as *const _,
                        _ => unreachable!(),
                    }
                }
            }
            .to_string()
        )
    }

    #[test]
    fn device_impl_to_tokens_from_shape_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::FromShape(FromShapeDeviceMethod::new(&config));
        let mut tokens = TokenStream::new();
        m.impl_to_tokens(&mut tokens);

        assert_eq!(
            tokens.to_string(),
            quote! {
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
            .to_string()
        )
    }

    #[test]
    fn device_cpp_impl_extent_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::Extent(ExtentDeviceMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
size_t extent_f64_Dim2_LayoutRight_DeviceSpace(const ViewHolder_f64_Dim2_LayoutRight_DeviceSpace* view, int dim) {
    return view->get_view().extent(dim);
}
"
        )
    }

    #[test]
    fn device_cpp_impl_data_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::Data(DataDeviceMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
const double* data_f64_Dim2_LayoutRight_DeviceSpace(const ViewHolder_f64_Dim2_LayoutRight_DeviceSpace* view) {
    return view->get_view().data();
}
"
        )
    }

    #[test]
    fn device_cpp_impl_get_view_is_empty() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::GetView(GetViewDeviceMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp, "")
    }

    #[test]
    fn device_cpp_impl_from_shape_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        let m = DeviceMethods::FromShape(FromShapeDeviceMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
ViewHolder_f64_Dim2_LayoutRight_DeviceSpace* create_view_f64_Dim2_LayoutRight_DeviceSpace(rust::Vec<size_t> dimensions, rust::Slice<const double> s) {
    Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace::memory_space> device_view(\"krokkos_view_f64_Dim2_LayoutRight_DeviceSpace\", dimensions[0],dimensions[1]);
    Kokkos::View<const double**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rust_view(s.data(), dimensions[0],dimensions[1]);
    Kokkos::deep_copy(device_view, rust_view);
    return new ViewHolder_f64_Dim2_LayoutRight_DeviceSpace(device_view);
}
"
        )
    }

    #[test]
    fn device_cpp_impl_from_shape_dim0_test() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim0, Layout::LayoutRight);
        let m = DeviceMethods::FromShape(FromShapeDeviceMethod::new(&config));
        let cpp = m.cpp_impl_to_string();

        assert_eq!(cpp,
"
ViewHolder_f64_Dim0_LayoutRight_DeviceSpace* create_view_f64_Dim0_LayoutRight_DeviceSpace(rust::Vec<size_t> dimensions, rust::Slice<const double> s) {
    Kokkos::View<double, Kokkos::LayoutRight, Kokkos::DefaultExecutionSpace::memory_space> device_view(\"krokkos_view_f64_Dim0_LayoutRight_DeviceSpace\");
    Kokkos::View<const double, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> rust_view(s.data());
    Kokkos::deep_copy(device_view, rust_view);
    return new ViewHolder_f64_Dim0_LayoutRight_DeviceSpace(device_view);
}
"
        )
    }
}
