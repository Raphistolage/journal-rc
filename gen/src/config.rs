use crate::parser::{Dimension, Layout, ToCppTypeStr, ViewDataType};
use quote::format_ident;
use syn::{Ident, Type};

// Struct holding the data_type, the dimension and the layout of a View to be implemented.
// This struct gives access to different methods to generate the Idents, Types and Strings necessary for the code generation in gen/src/lib.rs
#[derive(Debug, Clone, Copy)]
pub struct ConfigTypeDimLayout {
    data_type: ViewDataType,
    dimension: Dimension,
    layout: Layout,
}

impl ConfigTypeDimLayout {
    pub fn new(data_type: ViewDataType, dimension: Dimension, layout: Layout) -> Self {
        ConfigTypeDimLayout {
            data_type,
            dimension,
            layout,
        }
    }

    // Returns the data type of the view, in a String
    pub fn get_data_type(&self) -> Type {
        syn::parse_str(self.data_type.to_string().as_str()).unwrap()
    }

    // Returns the layout of the view, in a String
    pub fn get_layout(&self) -> String {
        self.layout.to_string()
    }

    // Returns the dimension of the view, in a String "Dim{i}"
    pub fn get_dimension_string(&self) -> String {
        self.dimension.to_string()
    }

    // Returns the C++ equivalent of the data type of the view, in a String
    pub fn get_cpp_type(&self) -> String {
        self.data_type.cpp_type()
    }

    // Returns the dimension of the view, in a u8
    pub fn get_dim_u8(&self) -> u8 {
        (&self.dimension).into()
    }

    // Returns a String which is a concatenation of '*', dimension times (useful for Kokkos' View template)
    pub fn get_kokkos_dim_stars(&self) -> String {
        '*'.to_string().repeat(self.get_dim_u8() as usize)
    }

    // Returns a concatenation of the data_type, the dimension and the layout, separated by '_', in a String.
    // Used for the functions, structs and enums declarations.
    pub fn get_raw_extension(&self) -> String {
        format!(
            "{}_{}_{}",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'HostSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, HostSpace>.
    pub fn get_host_extension(&self) -> String {
        format!(
            "{}_{}_{}_HostSpace",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'DeviceSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, DeviceSpace>.
    pub fn get_device_extension(&self) -> String {
        format!(
            "{}_{}_{}_DeviceSpace",
            self.data_type.to_string(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'HostSpace' without any separator, in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, HostSpace>.
    pub fn get_host_view_holder_ext_ident(&self) -> Ident {
        format_ident!(
            "{}{}{}HostSpace",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of the data_type, the dimension, the layout and 'DeviceSpace' without any separator, in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, DeviceSpace>.
    pub fn get_device_view_holder_ext_ident(&self) -> Ident {
        format_ident!(
            "{}{}{}DeviceSpace",
            self.data_type.to_string().to_uppercase(),
            self.dimension.to_string(),
            self.layout.to_string()
        )
    }

    // Returns a concatenation of 'ViewHolder', the data_type, the dimension, the layout and 'HostSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, HostSpace>.
    pub fn get_host_view_holder_ident(&self) -> Ident {
        format_ident!("ViewHolder_{}", self.get_host_extension())
    }

    // Returns a concatenation of 'ViewHolder', the data_type, the dimension, the layout and 'DeviceSpace', separated by '_', in a String.
    // Used for the functions, structs and enums declarations for the View<T,D,L, DeviceSpace>.
    pub fn get_device_view_holder_ident(&self) -> Ident {
        format_ident!("ViewHolder_{}", self.get_device_extension())
    }

    // Returns a Vector of Idents, of length the dimension of the view, used for functions that take a number of parameters equal to this dimension (for example indexation)
    pub fn get_args_idents(&self) -> Vec<Ident> {
        (0_usize..(&self.dimension).into())
            .map(|i| format_ident!("i{i}"))
            .collect::<Vec<Ident>>()
    }

    // Returns a Vector Types, of length the dimension of the view, used to specify the types of the Idents from 'get_args_ident' for functions declarations.
    pub fn get_args_types(&self) -> Vec<Type> {
        let usize_ty: Type = syn::parse_str("usize").unwrap();
        (0_usize..(&self.dimension).into())
            .map(|_| usize_ty.clone())
            .collect::<Vec<Type>>()
    }

    // Returns a String which is the concatenation of Kokkos::View<, followed with the template parameters associated to the view, then Kokkos::HostSpace>.
    pub fn get_kokkos_host_view_ty_str(&self) -> String {
        format!(
            "Kokkos::View<{}{}, Kokkos::{}, Kokkos::HostSpace>",
            self.get_cpp_type(),
            self.get_kokkos_dim_stars(),
            self.get_layout(),
        )
    }
    // Returns a String which is the concatenation of Kokkos::View<, followed with the template parameters associated to the view, then Kokkos::DefaultExecutionSpace::memory_space>.
    pub fn get_kokkos_device_view_ty_str(&self) -> String {
        format!(
            "Kokkos::View<{}{}, Kokkos::{}, Kokkos::DefaultExecutionSpace::memory_space>",
            self.get_cpp_type(),
            self.get_kokkos_dim_stars(),
            self.get_layout(),
        )
    }
    // Returns a String which is the concatenation of Kokkos::View<, followed with the template parameters associated to the view, then Kokkos::MemoryTraits<Kokkos::Unmanaged>>.
    pub fn get_kokkos_host_view_unmanaged_ty_str(&self) -> String {
        format!(
            "Kokkos::View<const {}{}, Kokkos::{}, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>",
            self.get_cpp_type(),
            self.get_kokkos_dim_stars(),
            self.get_layout(),
        )
    }

    // Returns a comma if the dimension of the view is greater than 0. This prevents the C++ code generation to have a trailing comma in the arguments passed to functions with dimension linked arguments.
    pub fn get_conditional_comma(&self) -> String {
        if self.get_dim_u8() > 0 {
            String::from(",")
        } else {
            String::default()
        }
    }

    // Returns a String which is a concatenation of 'size_t i{k},', dimension times, representing the indexes over the different dimensions of the view, used as parameters by some functions.
    pub fn get_view_indexes_args(&self) -> String {
        let mut at_view_index_args = (0..self.get_dim_u8())
            .map(|i| format!("size_t i{},", i))
            .collect::<String>();
        at_view_index_args.pop();
        at_view_index_args
    }

    // Returns a String which is the concatenation of 'i{k},', used as parameters of dimension number, used, for example, for indexing the views along their multiple dimensions.
    pub fn get_view_indexes(&self) -> String {
        let mut at_view_index = (0..self.get_dim_u8())
            .map(|i| format!("i{},", i))
            .collect::<String>();
        at_view_index.pop();
        at_view_index
    }

    // Returns a String which is the concatenation of 'dimensions[{i}],', dimension times, used for the views creation to index through the dimensions passed as parameters inside a Rust::Slice.
    pub fn get_dimensions_args(&self) -> String {
        let mut create_view_dims_args = (0..self.get_dim_u8())
            .map(|i| format!("dimensions[{}],", i))
            .collect::<String>();
        create_view_dims_args.pop();
        create_view_dims_args
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_creates_config_with_correct_values() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);

        assert_eq!(config.data_type, ViewDataType::F64);
        assert_eq!(config.dimension, Dimension::Dim2);
        assert_eq!(config.layout, Layout::LayoutRight);
    }

    #[test]
    fn test_all_data_types() {
        let test_cases = vec![
            (ViewDataType::F64, "f64"),
            (ViewDataType::F32, "f32"),
            (ViewDataType::I64, "i64"),
            (ViewDataType::I32, "i32"),
            (ViewDataType::I16, "i16"),
            (ViewDataType::I8, "i8"),
            (ViewDataType::U64, "u64"),
            (ViewDataType::U32, "u32"),
            (ViewDataType::U16, "u16"),
            (ViewDataType::U8, "u8"),
        ];

        for (data_type, expected_prefix) in test_cases {
            let config = ConfigTypeDimLayout::new(data_type, Dimension::Dim1, Layout::LayoutRight);
            assert!(config.get_raw_extension().starts_with(expected_prefix));
        }
    }

    #[test]
    fn test_all_dimensions() {
        let test_cases = vec![
            (Dimension::Dim0, "Dim0"),
            (Dimension::Dim1, "Dim1"),
            (Dimension::Dim2, "Dim2"),
            (Dimension::Dim3, "Dim3"),
            (Dimension::Dim4, "Dim4"),
            (Dimension::Dim5, "Dim5"),
            (Dimension::Dim6, "Dim6"),
            (Dimension::Dim7, "Dim7"),
        ];

        for (dimension, expected_dim) in test_cases {
            let config =
                ConfigTypeDimLayout::new(ViewDataType::F64, dimension, Layout::LayoutRight);
            assert!(config.get_raw_extension().contains(expected_dim));
        }
    }

    #[test]
    fn test_all_layouts() {
        let config_right =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim1, Layout::LayoutRight);
        let config_left =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim1, Layout::LayoutLeft);

        assert!(config_right.get_raw_extension().contains("LayoutRight"));
        assert!(config_left.get_raw_extension().contains("LayoutLeft"));
    }

    #[test]
    fn test_get_raw_extension_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(config.get_raw_extension(), "f64_Dim2_LayoutRight");
    }

    #[test]
    fn test_get_host_extension_i16_dim4_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::I16, Dimension::Dim4, Layout::LayoutRight);
        assert_eq!(
            config.get_host_extension(),
            "i16_Dim4_LayoutRight_HostSpace"
        );
    }

    #[test]
    fn test_get_device_extension_u64_dim6_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::U64, Dimension::Dim6, Layout::LayoutRight);
        assert_eq!(
            config.get_device_extension(),
            "u64_Dim6_LayoutRight_DeviceSpace"
        );
    }

    #[test]
    fn test_get_host_view_holder_ext_ident_u16_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::U16, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_host_view_holder_ext_ident().to_string(),
            "U16Dim2LayoutRightHostSpace"
        );
    }

    #[test]
    fn test_get_device_view_holder_ext_ident_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_device_view_holder_ext_ident().to_string(),
            "F64Dim2LayoutRightDeviceSpace"
        );
    }

    #[test]
    fn test_get_host_view_holder_ident_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_host_view_holder_ident().to_string(),
            "ViewHolder_f64_Dim2_LayoutRight_HostSpace"
        );
    }

    #[test]
    fn test_get_device_view_holder_ident_f64_dim2_layout_right() {
        let config =
            ConfigTypeDimLayout::new(ViewDataType::F64, Dimension::Dim2, Layout::LayoutRight);
        assert_eq!(
            config.get_device_view_holder_ident().to_string(),
            "ViewHolder_f64_Dim2_LayoutRight_DeviceSpace"
        );
    }
}
