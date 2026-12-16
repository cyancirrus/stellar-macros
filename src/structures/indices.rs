#![allow(unused)]
use proc_macro2::TokenStream;
use crate::avx2::emitters;
use crate::instructs::perms::{interleave_partitions, riffle, riffle_partitions};
use proc_macro;
use proc_macro2::Ident;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Expr, Result, Token, parse_macro_input};

pub fn index_matrix(ptr: &Expr, stride: &Expr, row: usize, col: usize) -> TokenStream {
    match (row, col) {
        (0, 0) => quote! { #ptr },
        (0, c) => quote! { #ptr.add(#c) },
        (1, 0) => quote! { #ptr.add(#stride) },
        (r, 0) => quote! { #ptr.add(#stride * #r) },
        (1, c) => quote! { #ptr.add(#stride + #c) },
        (r, c) => quote! { #ptr.add(#stride * #r + #c) },
    }
}
