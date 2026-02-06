/// Structs and syn::parse::Parse implementation to properly recover the configurations specified in the krokkos_init_configs parameters.
use syn::{LitInt, Path, Token, parenthesized, parse::ParseStream};

// The data types we want to accept inside the views.
// This is subject to change.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum ViewDataType {
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for ViewDataType {
    fn to_string(&self) -> String {
        match self {
            ViewDataType::F64 => "f64".to_string(),
            ViewDataType::F32 => "f32".to_string(),
            ViewDataType::I64 => "i64".to_string(),
            ViewDataType::I32 => "i32".to_string(),
            ViewDataType::I16 => "i16".to_string(),
            ViewDataType::I8 => "i8".to_string(),
            ViewDataType::U64 => "u64".to_string(),
            ViewDataType::U32 => "u32".to_string(),
            ViewDataType::U16 => "u16".to_string(),
            ViewDataType::U8 => "u8".to_string(),
        }
    }
}

impl syn::parse::Parse for ViewDataType {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let path: Path = input.parse()?;
        let ident = path.get_ident();

        match ident {
            Some(s) => match s.to_string().as_str() {
                "f64" => Ok(ViewDataType::F64),
                "f32" => Ok(ViewDataType::F32),
                "u64" => Ok(ViewDataType::U64),
                "u32" => Ok(ViewDataType::U32),
                "u16" => Ok(ViewDataType::U16),
                "u8" => Ok(ViewDataType::U8),
                "i64" => Ok(ViewDataType::I64),
                "i32" => Ok(ViewDataType::I32),
                "i16" => Ok(ViewDataType::I16),
                "i8" => Ok(ViewDataType::I8),
                _ => Err(syn::Error::new_spanned(
                    path,
                    "expected : f64, f32, i64, i32, i16, i8, u64, u32, u16, u8 ",
                )),
            },
            _ => Err(syn::Error::new_spanned(
                path,
                "expected : f64, f32, i64, i32, i16, i8, u64, u32, u16, u8  ",
            )),
        }
    }
}

/// Trait for converting a Rust type into its corresponding C++ type.
///
/// The C++ types are returned as String.
pub(crate) trait ToCppTypeStr {
    fn cpp_type(&self) -> String;
}

impl ToCppTypeStr for ViewDataType {
    fn cpp_type(&self) -> String {
        match self {
            ViewDataType::F64 => "double".to_string(),
            ViewDataType::F32 => "float".to_string(),
            ViewDataType::I64 => "std::int64_t".to_string(),
            ViewDataType::I32 => "std::int32_t".to_string(),
            ViewDataType::I16 => "std::int16_t".to_string(),
            ViewDataType::I8 => "std::int8_t".to_string(),
            ViewDataType::U64 => "std::uint64_t".to_string(),
            ViewDataType::U32 => "std::uint32_t".to_string(),
            ViewDataType::U16 => "std::uint16_t".to_string(),
            ViewDataType::U8 => "std::uint8_t".to_string(),
        }
    }
}

/// This enum represents the number of dimensions of a View.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Dimension {
    Dim0,
    Dim1,
    Dim2,
    Dim3,
    Dim4,
    Dim5,
    Dim6,
    Dim7,
}

impl syn::parse::Parse for Dimension {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let lit: LitInt = input.parse()?;
        let val = lit.base10_parse::<u8>()?;
        match val {
            0 => Ok(Dimension::Dim0),
            1 => Ok(Dimension::Dim1),
            2 => Ok(Dimension::Dim2),
            3 => Ok(Dimension::Dim3),
            4 => Ok(Dimension::Dim4),
            5 => Ok(Dimension::Dim5),
            6 => Ok(Dimension::Dim6),
            7 => Ok(Dimension::Dim7),
            _ => Err(syn::Error::new_spanned(
                lit,
                "Number of dimension must be between 0 and 7",
            )),
        }
    }
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for Dimension {
    fn to_string(&self) -> String {
        match self {
            Dimension::Dim0 => "Dim0".to_string(),
            Dimension::Dim1 => "Dim1".to_string(),
            Dimension::Dim2 => "Dim2".to_string(),
            Dimension::Dim3 => "Dim3".to_string(),
            Dimension::Dim4 => "Dim4".to_string(),
            Dimension::Dim5 => "Dim5".to_string(),
            Dimension::Dim6 => "Dim6".to_string(),
            Dimension::Dim7 => "Dim7".to_string(),
        }
    }
}

impl From<&Dimension> for u8 {
    fn from(value: &Dimension) -> Self {
        match value {
            Dimension::Dim0 => 0,

            Dimension::Dim1 => 1,

            Dimension::Dim2 => 2,

            Dimension::Dim3 => 3,

            Dimension::Dim4 => 4,

            Dimension::Dim5 => 5,

            Dimension::Dim6 => 6,

            Dimension::Dim7 => 7,
        }
    }
}

impl From<&Dimension> for usize {
    fn from(value: &Dimension) -> Self {
        let dim_u8: u8 = value.into();
        dim_u8 as usize
    }
}

/// This enum represents the desired Layout of the View (associated to Kokkos::LayoutRight and Kokkos::LayoutLeft)
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Layout {
    LayoutRight,
    LayoutLeft,
}

impl syn::parse::Parse for Layout {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let path: Path = input.parse()?;
        let ident = path.get_ident();

        match ident {
            Some(s) => match s.to_string().as_str() {
                "LayoutRight" => Ok(Layout::LayoutRight),
                "LayoutLeft" => Ok(Layout::LayoutLeft),
                _ => Err(syn::Error::new_spanned(
                    path,
                    "expected : LayoutLeft or LayoutRight ",
                )),
            },
            _ => Err(syn::Error::new_spanned(
                path,
                "expected : LayoutLeft or LayoutRight ",
            )),
        }
    }
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for Layout {
    fn to_string(&self) -> String {
        match self {
            Layout::LayoutLeft => "LayoutLeft".to_string(),
            Layout::LayoutRight => "LayoutRight".to_string(),
        }
    }
}

/// This represents the View's memory space.
///
/// For now we simplify the implementation by restraining it to HostSpace and DeviceSpace, but a future (more complete) implem could cover all the
/// memory spaces covered by Kokkos.
#[derive(Debug, PartialEq)]
pub enum MemSpace {
    HostSpace,
    DeviceSpace,
}

#[allow(clippy::to_string_trait_impl)]
impl ToString for MemSpace {
    fn to_string(&self) -> String {
        match self {
            MemSpace::HostSpace => "HostSpace".to_string(),
            MemSpace::DeviceSpace => "DeviceSpace".to_string(),
        }
    }
}

/// The structure storing a View configuration specified by the user.
///
/// The generator will go through an iterator of ViewConfig to generate the bridge functions and types for each.
#[derive(Debug)]
pub struct ViewConfigParser {
    pub data_type: ViewDataType,
    pub dimension: Dimension,
    pub layout: Layout,
}

impl syn::parse::Parse for ViewConfigParser {
    fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
        let content;
        parenthesized!(content in input);
        let data_type: ViewDataType = content.parse()?;
        content.parse::<Token![,]>()?;
        let dimension: Dimension = content.parse()?;
        content.parse::<Token![,]>()?;
        let layout: Layout = content.parse()?;

        Ok(Self {
            data_type,
            dimension,
            layout,
        })
    }
}
