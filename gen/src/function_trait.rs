use quote::ToTokens;

// Trait responsible for the functions generation. The three parts are to be used in different quote! and String generation : 
// - get_func_decls_config returns a struct implementing ToTokens, to be used in the functions declarations inside the generated Cxx bridge
// - get_func_matchs_config returns a struct implementing ToTokens, to be used in the user exposed function, inside the match over the ViewHolder type.
// - get_func_cpp_config returns a struct implementing ToString, to be used for producing a String corresponding to the C++ implementation of the function.
pub trait FunctionBridgeGenerator {
    fn get_func_decls_config(&self) -> impl ToTokens;
    fn get_func_matchs_config(&self) -> impl ToTokens;
    fn get_func_cpp_config(&self) -> impl ToString;
}
