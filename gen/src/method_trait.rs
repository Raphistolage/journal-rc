use quote::ToTokens;

// Trait responsible for the View's methods generation. The three parts are to be used in different quote! and String generation :
// - get_method_rust_config returns a struct implementing ToTokens, to be used in the functions declarations inside the generated Cxx bridge
// - get_method_decl_config returns a struct implementing ToTokens, to be used in the user exposed function, inside the match over the ViewHolder type.
// - get_cpp_config returns a struct implementing ToString, to be used for producing a String corresponding to the C++ implementation of the function.
pub trait MethodBridgeGenerator {
    fn get_method_rust_impl_config(&self) -> impl ToTokens;
    fn get_method_decl_config(&self) -> impl ToTokens;
    fn get_cpp_config(&self) -> impl ToString;
}
