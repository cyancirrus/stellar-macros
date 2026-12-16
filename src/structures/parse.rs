#![allow(unused)]
use crate::avx2::emitters;
use crate::instructs::perms::{interleave_partitions, riffle, riffle_partitions};
use proc_macro;
use proc_macro2::Ident;
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Expr, Result, Token, parse_macro_input};

macro_rules! parse_next {
    ($args:expr, $input:expr) => {
        $args.next().ok_or($input.error("variable not found"))?
    };
}
macro_rules! parse_ident {
    ($args:expr, $input:expr) => {
        match parse_next!($expr, $input) {
            Expr::Path(p) => p.path.get_ident().unwrap(),
            _ => panic!("unexpected identifier"),
        }
    };
}
pub struct KernelArgs {
    // xptr: Ident,
    // yptr: Ident,
    pub(crate) xptr: Expr,
    pub(crate) yptr: Expr,
    pub(crate) tptr: Expr,
    pub(crate) m: Expr,
    pub(crate) p: Expr,
    pub(crate) n: Expr,
    pub(crate) s_x: Expr,
    pub(crate) s_y: Expr,
    pub(crate) s_t: Expr,
}
impl Parse for KernelArgs {
    fn parse(input: ParseStream) -> Result<Self> {
        let args = Punctuated::<Expr, Token![,]>::parse_terminated(input)?;
        let mut args = args.into_iter();
        Ok(Self {
            // xptr: parse_ident!(args, input),
            // yptr: parse_ident!(args, input),
            xptr: parse_next!(args, input),
            yptr: parse_next!(args, input),
            tptr: parse_next!(args, input),
            m: parse_next!(args, input),
            p: parse_next!(args, input),
            n: parse_next!(args, input),
            s_x: parse_next!(args, input),
            s_y: parse_next!(args, input),
            s_t: parse_next!(args, input),
        })
    }
}
