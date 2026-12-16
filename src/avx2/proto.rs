#![allow(unused)]
use crate::avx2::emitters;
use crate::instructs::perms::{interleave_partitions, riffle, riffle_partitions};
use crate::structures::indices::index_matrix;
use crate::structures::parse::KernelArgs;
use proc_macro;
use proc_macro2::{Ident, TokenStream};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Expr, Result, Token, parse_macro_input};

pub type Vars = Vec<Ident>;
pub type Args = Vec<Expr>;
pub type Instr = Vec<TokenStream>;

// only need to mask b in Ab = y; and then change the instructions
// b should go into the ymm

pub fn fma_product(tids: &Vars, yids: &Vars, xptr: &Expr, s_x: &Expr, m: usize, k: usize) -> Instr {
    let mut products = Vec::with_capacity(m * k);
    // change this to a triangle product ie
    // for y in all y
    // for x in 0..y
    for (bdx, b) in yids.iter().enumerate() {
        // do a solve for the one
        // tidx = tidx / xidx;
        for (idx, ident) in tids.iter().enumerate().skip(bdx + 1) {
            let addr = index_matrix(xptr, s_x, idx, bdx);
            products.push(quote! {
                #ident = fma_accum(#ident, #addr, #b);
            });
        }
    }
    products
}

fn handle_diagonal(input: proc_macro::TokenStream, i:usize, k:usize) -> proc_macro::TokenStream {
    let args = parse_macro_input!(input as KernelArgs);
    let KernelArgs { xptr, yptr, tptr, m, p, n, s_x, s_y, s_t} = args;
    let mask_m = emitters::name("mask_m");
    let mask_n = emitters::name("mask_n");
    let mask_t = emitters::name("mask_t");
    let thresh = emitters::name("threshold");
    let tids = emitters::name_range("m", i);
    let yids = emitters::name_range("b", k);
    // instructs
    let load_mask_m = emitters::init_var(&mask_m, &quote! { MASK[#m] });
    let load_mask_n = emitters::init_var(&mask_n, &quote! { MASK[#n] });
    let load_mask_f = emitters::init_var(&mask_t, &quote! { #mask_n });
    let load_thresh = emitters::init_var(&thresh, &quote! { #m.min(#p) });
    let load_tvecs = emitters::mload_vecs(&mask_m, &tids, &tptr, &s_t, i);
    let load_yvecs = emitters::mload_vecs(&mask_n, &yids, &yptr, &s_y, k);
    let inc_yptr = emitters::increment(&yptr, &s_y, k, 0);
    let inc_xptr = emitters::increment(&xptr, &s_x, 0, k);
    quote! {
        unsafe {
            #load_mask_m
            #load_mask_n
            for _ in 0..#m {


            }
    
        }
    };
    quote! {
        unsafe { () }
    }.into()
}


#[rustfmt::skip]
fn forward_substitution(input: proc_macro::TokenStream, i:usize, k:usize) -> proc_macro::TokenStream {
    let args = parse_macro_input!(input as KernelArgs);
    let KernelArgs { xptr, yptr, tptr, m, p, n, s_x, s_y, s_t} = args;
    let mask_m = emitters::name("mask_m");
    let mask_n = emitters::name("mask_n");
    let mask_t = emitters::name("mask_t");
    let thresh = emitters::name("threshold");
    let tids = emitters::name_range("m", i);
    let yids = emitters::name_range("b", k);
    // instructs
    let load_mask_m = emitters::init_var(&mask_m, &quote! { MASK[#m] });
    let load_mask_n = emitters::init_var(&mask_n, &quote! { MASK[#n] });
    let load_mask_f = emitters::init_var(&mask_t, &quote! { #mask_n });
    let load_thresh = emitters::init_var(&thresh, &quote! { #m.min(#p) });
    let load_tvecs = emitters::mload_vecs(&mask_m, &tids, &tptr, &s_t, i);
    let load_yvecs = emitters::mload_vecs(&mask_n, &yids, &yptr, &s_y, k);
    let inc_yptr = emitters::increment(&yptr, &s_y, k, 0);
    let inc_xptr = emitters::increment(&xptr, &s_x, 0, k);
    quote! {
        unsafe { () }
    }.into()
}
