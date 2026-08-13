use std::time::{Duration, Instant};

fn main() {
    let s = r#"1996: Philadelphia, PA, USA "Optimality and inefficiency: What isn't a cost model of the lambda calculus?" (Julia Lawall and Harry Mairson); 1997: Amsterdam, Netherlands "Functional reactive animation" (Conal Elliott and Paul Hudak); 1998: Baltimore, MD, USA "Cayenne - a language with dependent types" (Lennart Augustsson); 1999: Paris, France "Haskell and XML: Generic combinators or type-based translation?" (Malcolm Wallace and Colin Runciman); 2000: Montreal, Canada "QuickCheck: a lightweight tool for random testing of Haskell programs" (Koen Claessen and John Hughes); 2001: Florence, Italy "Recursive Structures for Standard ML" (Claudio Russo); 2002: Pittsburgh, PA, USA "Contracts for higher-order functions" (Robert Findler and Matthias Felleisen); 2003: Uppsala, Sweden "MLF: Raising ML to the Power of System F" (Didier Le Botlan and Didier Remy); 2004: Snowbird, UT, USA "Scrap More Boilerplate: Reflection, Zips, and Generalised Casts" (Ralf Lammel and Simon Peyton Jones); 2005: Tallinn, Estonia "Associated Type Synonyms" (Manuel M. T. Chakravarty, Gabriele Keller, and Simon Peyton Jones); 2006: Portland, OR, USA "Simple unification-based type inference for GADTs" (Simon Peyton Jones, Dimitrios Vytiniotis, Stephanie Weirich, and Geoffrey Washburn); 2007: Freiburg, Germany "Ott: Effective Tool Support for the Working Semanticist" (Peter Sewell, Francesco Zappa Nardelli, Scott Owens, Gilles Peskine, Thomas Ridge, Susmit Sarkar, and Rok Strnisa); 2008: Victoria, BC, Canada "Parametric higher-order abstract syntax for mechanized semantics" (Adam Chlipala); 2009: Edinburgh, UK "Runtime Support for Multicore Haskell" (Simon Marlow, Simon Peyton Jones, and Satnam Singh); 2010: Baltimore, MD, USA "Abstracting abstract machines" (David Van Horn and Matthew Might); 2011: Tokyo, Japan "Frenetic: a network programming language" (Nate Foster, Rob Harrison, Michael Freedman, Christopher Monsanto, Jennifer Rexford, Alex Story, and David Walker); 2012: Copenhagen, Denmark "Addressing covert termination and timing channels in concurrent information flow systems" (Deian Stefan, Alejandro Russo, Pablo Buiras, Amit Levy, John C. Mitchell and David Mazieres); 2013: Boston, MA, USA "Handlers in Action" (Ohad Kammar, Sam Lindley, and Nicolas Oury); 2014: Gothenburg, Sweden "Refinement Types for Haskell" (Niki Vazou, Eric L. Seidel, Ranjit Jhala, Dimitrios Vytiniotis, and Simon Peyton-Jones); 2015: Vancouver, BC, Canada "1ML - core and modules united (F-ing first-class modules)" (Andreas Rossberg); 2016: Nara, Japan; 2017: Oxford, UK; 2018: St. Louis, MO, USA; 2019: Berlin, Germany; 2020: Jersey City, NJ, USA (virtual); 2021: Daejeon, South Korea (virtual); 2022: Ljubljana, Slovenia; 2023: Seattle, WA, USA; 2024: Milan, Italy; 2025: Singapore, Singapore; 2026: Indianapolis, IN, USA"#;

    let codes: Vec<i64> = s.chars().map(|c| c as i64).collect();
    let ops = optimal_ops(&codes);
    let tokens: Vec<Tok> = ops
        .into_iter()
        .map(|op| match op {
            Op::LoadBig(v) => Tok::NumBacktick(v.to_string()),
            Op::LoadSmall(d) => Tok::Bare(std::char::from_digit(d as u32, 10).unwrap()),
            Op::Char(c) => Tok::Bare(c),
        })
        .collect();

    let budget = Duration::from_secs(20);
    let (width, pre_pads, pads, height) = search_best(&tokens, budget);
    let score = height.max(width + 3);
    eprintln!("chosen width={} height={} score={}", width, height, score);

    let mut grid_chars: Vec<Vec<char>> = Vec::with_capacity(height);
    let mut scratch = vec![0u32; width];
    let mut stats = (0u64, 0u64);
    run(
        &tokens,
        &pre_pads,
        &pads,
        width,
        &mut scratch,
        Some(&mut grid_chars),
        Some(&mut stats),
    );
    eprintln!(
        "  reactive_fill_cells={} row_break_waste_cells={}",
        stats.0, stats.1
    );

    let grid: Vec<String> = grid_chars
        .into_iter()
        .map(|r| r.into_iter().collect())
        .collect();
    let answer = add_border(&grid);
    println!("{}", answer.join("\n"));
}

// =====================================================================
// Part 1: cheapest instruction sequence using the two-hand (A/B) machine,
// now including the 7 arithmetic/bitwise ops and backtick-free
// single-digit (0-9) literals.
//
// As before, only the *current* (A, B) matters for the future, so this
// is a DP over that finite state space. What changed is how many ways
// there now are to reach the next required value X_i from a state
// (a, b), each with a different cost:
//
//   -- landing with B unchanged (== b) --
//   1. a == X_i                                  cost 1  (`s`)
//   2. direct load of X_i                         cost loadcost(X_i)+1
//   3. `a op b == X_i` directly, no load           cost 2  (op, s)
//   4. `d op b == X_i` for some digit d in 0..=9   cost 3  (d, op, s)
//
//   -- landing with B set to old A (== a) --
//   5. b == X_i                                    cost 2  (W, s)
//   6. `M` then direct load of X_i                  cost loadcost(X_i)+2
//   7. `M` then `d op a == X_i` for some d in 0..=9  cost 4  (M, d, op, s)
//   8. `W` then `b op a == X_i`                      cost 3  (W, op, s)
//
// loadcost(v) = 1 if v is a single digit (0-9, no backticks needed),
// else digits(v) + 2 (backtick-wrapped).
//
// Options 4 and 7 are the "M1+s" / "M1~s" trick from your message,
// generalized over every operator and every digit 0-9. Since `+`, `&`,
// `|`, `~` are commutative, `a op b` and `b op a` give the same value,
// so option 3 already covers them in both "directions"; option 8 mainly
// matters for `-`, `{`, `}`, which are order-sensitive.
// =====================================================================
#[derive(Clone, Copy, Debug)]
enum Op {
    LoadBig(i64),
    LoadSmall(u8),
    Char(char),
}

const OPS: [u8; 7] = [b'+', b'-', b'&', b'|', b'~', b'{', b'}'];

fn op_apply(op: u8, a: i64, b: i64) -> i64 {
    match op {
        b'+' => a.wrapping_add(b),
        b'-' => a.wrapping_sub(b),
        b'&' => a & b,
        b'|' => a | b,
        b'~' => a ^ b,
        b'{' => {
            if !(0..=63).contains(&b) {
                0
            } else {
                a.wrapping_shl(b as u32)
            }
        }
        b'}' => {
            if b < 0 {
                0
            } else if b > 63 {
                if a < 0 { -1 } else { 0 }
            } else {
                a >> b
            }
        }
        _ => unreachable!(),
    }
}

fn digit_len(v: i64) -> usize {
    v.to_string().len()
}

fn load_cost(v: i64) -> usize {
    if (0..10).contains(&v) {
        1
    } else {
        digit_len(v) + 2
    }
}

const INF: u32 = u32::MAX / 4;

/// How a transition into the "B unchanged" slot was achieved.
#[derive(Clone, Copy, Default)]
struct MethodB {
    cost: u32,
    kind: u8, // 0=identity,1=load,2=direct-op,3=digit-op
    op: u8,
    digit: u8,
}
/// How a transition into the "B := old A" slot was achieved.
#[derive(Clone, Copy, Default)]
struct MethodA {
    cost: u32,
    kind: u8, // 0=swap,1=m-load,2=m-digit-op,3=w-op
    op: u8,
    digit: u8,
}

fn optimal_ops(codes: &[i64]) -> Vec<Op> {
    let mut alphabet: Vec<i64> = codes.to_vec();
    alphabet.push(0);
    alphabet.sort_unstable();
    alphabet.dedup();
    let k = alphabet.len();
    let idx_of = |v: i64| -> usize { alphabet.binary_search(&v).unwrap() };
    let zero_idx = idx_of(0);
    let n = codes.len();

    let mut cost = vec![INF; k * k];
    cost[zero_idx * k + zero_idx] = 0;

    // history[step][state] = (prev_state, choice, method-details)
    struct Hist {
        prev: u32,
        choice: u8,
        kind: u8,
        op: u8,
        digit: u8,
    }
    let mut history: Vec<Vec<Hist>> = Vec::with_capacity(n);

    // scratch buffers reused every step
    let mut opt7 = vec![MethodB::default(); k]; // best "digit op b" per b, cost 3
    let mut opt8 = vec![MethodA::default(); k]; // best "digit op a" per a, cost 4

    for &code in codes {
        let x = code;
        let xi = idx_of(x) as u32;
        let lc = load_cost(x) as u32;

        // Precompute opt7[b] = best (op,digit) with digit(0..=9) op b == x, cost 3
        for b_idx in 0..k {
            let bval = alphabet[b_idx];
            let mut best = MethodB {
                cost: INF,
                kind: 3,
                op: 0,
                digit: 0,
            };
            for d in 0..10u8 {
                for &op in OPS.iter() {
                    if op_apply(op, d as i64, bval) == x && 3 < best.cost {
                        best = MethodB {
                            cost: 3,
                            kind: 3,
                            op,
                            digit: d,
                        };
                    }
                }
            }
            opt7[b_idx] = best;
        }
        // Precompute opt8[a] = best (op,digit) with digit(0..=9) op a == x, cost 4
        for a_idx in 0..k {
            let aval = alphabet[a_idx];
            let mut best = MethodA {
                cost: INF,
                kind: 2,
                op: 0,
                digit: 0,
            };
            for d in 0..10u8 {
                for &op in OPS.iter() {
                    if op_apply(op, d as i64, aval) == x && 4 < best.cost {
                        best = MethodA {
                            cost: 4,
                            kind: 2,
                            op,
                            digit: d,
                        };
                    }
                }
            }
            opt8[a_idx] = best;
        }

        let mut next_cost = vec![INF; k * k];
        let mut next_hist: Vec<Hist> = (0..k * k)
            .map(|_| Hist {
                prev: 0,
                choice: 0,
                kind: 0,
                op: 0,
                digit: 0,
            })
            .collect();

        for a_idx in 0..k {
            let aval = alphabet[a_idx];
            for b_idx in 0..k {
                let bval = alphabet[b_idx];
                let cur = cost[a_idx * k + b_idx];
                if cur >= INF {
                    continue;
                }
                let state = (a_idx * k + b_idx) as u32;

                // ---- land with B unchanged (== b) ----
                let mut m1 = MethodB {
                    cost: if aval == x { 1 } else { INF },
                    kind: 0,
                    op: 0,
                    digit: 0,
                };
                let load1 = MethodB {
                    cost: lc + 1,
                    kind: 1,
                    op: 0,
                    digit: 0,
                };
                if load1.cost < m1.cost {
                    m1 = load1;
                }
                for &op in OPS.iter() {
                    if op_apply(op, aval, bval) == x && 2 < m1.cost {
                        m1 = MethodB {
                            cost: 2,
                            kind: 2,
                            op,
                            digit: 0,
                        };
                    }
                }
                if opt7[b_idx].cost < m1.cost {
                    m1 = opt7[b_idx];
                }

                // ---- land with B := old A ----
                let mut m2 = MethodA {
                    cost: if bval == x { 2 } else { INF },
                    kind: 0,
                    op: 0,
                    digit: 0,
                };
                let load2 = MethodA {
                    cost: lc + 2,
                    kind: 1,
                    op: 0,
                    digit: 0,
                };
                if load2.cost < m2.cost {
                    m2 = load2;
                }
                if opt8[a_idx].cost < m2.cost {
                    m2 = opt8[a_idx];
                }
                for &op in OPS.iter() {
                    if op_apply(op, bval, aval) == x && 3 < m2.cost {
                        m2 = MethodA {
                            cost: 3,
                            kind: 3,
                            op,
                            digit: 0,
                        };
                    }
                }

                let ns1 = xi as usize * k + b_idx;
                let c1 = cur + m1.cost;
                if c1 < next_cost[ns1] {
                    next_cost[ns1] = c1;
                    next_hist[ns1] = Hist {
                        prev: state,
                        choice: 0,
                        kind: m1.kind,
                        op: m1.op,
                        digit: m1.digit,
                    };
                }

                let ns2 = xi as usize * k + a_idx;
                let c2 = cur + m2.cost;
                if c2 < next_cost[ns2] {
                    next_cost[ns2] = c2;
                    next_hist[ns2] = Hist {
                        prev: state,
                        choice: 1,
                        kind: m2.kind,
                        op: m2.op,
                        digit: m2.digit,
                    };
                }
            }
        }

        cost = next_cost;
        history.push(next_hist);
    }

    let (mut state, best_cost) = cost
        .iter()
        .enumerate()
        .min_by_key(|&(_, c)| *c)
        .map(|(s, c)| (s as u32, *c))
        .unwrap();
    eprintln!(
        "DP: n={} distinct_codes={} optimal_instruction_chars={}",
        n, k, best_cost
    );

    // Backtrack.
    let mut steps: Vec<(u32, u8, u8, u8, u8)> = Vec::with_capacity(n); // prev,choice,kind,op,digit
    for step in (0..n).rev() {
        let h = &history[step][state as usize];
        steps.push((h.prev, h.choice, h.kind, h.op, h.digit));
        state = h.prev;
    }
    steps.reverse();

    let mut ops = Vec::new();
    for (i, &code) in codes.iter().enumerate() {
        let (prev, choice, kind, op, digit) = steps[i];
        let a_prev = alphabet[(prev as usize) / k];
        let b_prev = alphabet[(prev as usize) % k];
        let _ = a_prev;
        let _ = b_prev;

        let emit_load = |ops: &mut Vec<Op>, v: i64| {
            if (0..10).contains(&v) {
                ops.push(Op::LoadSmall(v as u8));
            } else {
                ops.push(Op::LoadBig(v));
            }
        };

        if choice == 0 {
            match kind {
                0 => ops.push(Op::Char('s')),
                1 => {
                    emit_load(&mut ops, code);
                    ops.push(Op::Char('s'));
                }
                2 => {
                    ops.push(Op::Char(op as char));
                    ops.push(Op::Char('s'));
                }
                3 => {
                    ops.push(Op::LoadSmall(digit));
                    ops.push(Op::Char(op as char));
                    ops.push(Op::Char('s'));
                }
                _ => unreachable!(),
            }
        } else {
            match kind {
                0 => {
                    ops.push(Op::Char('W'));
                    ops.push(Op::Char('s'));
                }
                1 => {
                    ops.push(Op::Char('M'));
                    emit_load(&mut ops, code);
                    ops.push(Op::Char('s'));
                }
                2 => {
                    ops.push(Op::Char('M'));
                    ops.push(Op::LoadSmall(digit));
                    ops.push(Op::Char(op as char));
                    ops.push(Op::Char('s'));
                }
                3 => {
                    ops.push(Op::Char('W'));
                    ops.push(Op::Char(op as char));
                    ops.push(Op::Char('s'));
                }
                _ => unreachable!(),
            }
        }
    }
    ops
}

// =====================================================================
// Part 2: pack the op sequence into a boustrophedon grid.
//
// `NumBacktick` is a multi-digit number wrapped in `` ` `` (safe from
// vertical misreads via the usual backtick-parity trick). `Bare` is any
// single bare character with NO backtick protection -- this now covers
// not just `s`/`M`/`W` but also a bare single digit (0-9) and the new
// operator characters. All of these get the same treatment: never place
// one on a column whose backtick count (from rows above) is odd.
// =====================================================================
#[derive(Clone)]
enum Tok {
    NumBacktick(String),
    Bare(char),
}

fn num_token_count(tokens: &[Tok]) -> usize {
    tokens
        .iter()
        .filter(|t| matches!(t, Tok::NumBacktick(_)))
        .count()
}

fn build_visual(digits: &str, pad: usize, is_ltr: bool) -> Vec<char> {
    let mut v: Vec<char> = Vec::with_capacity(digits.len() + 2 + pad);
    v.push('`');
    v.extend(digits.chars());
    for _ in 0..pad {
        v.push(' ');
    }
    v.push('`');
    if !is_ltr {
        v.reverse();
    }
    v
}

fn push_row(grid: &mut Vec<Vec<char>>, content: &[char], row_idx: usize, width: usize) {
    let is_ltr = row_idx % 2 == 0;
    let mut row = vec![' '; width];
    row[1..1 + content.len()].copy_from_slice(content);
    row[0] = if row_idx == 0 {
        '@'
    } else if is_ltr {
        '>'
    } else {
        'v'
    };
    row[width - 1] = if is_ltr { 'v' } else { '<' };
    grid.push(row);
}

fn run(
    tokens: &[Tok],
    pre_pads: &[u8],
    pads: &[u8],
    width: usize,
    col_backticks: &mut [u32],
    mut grid_out: Option<&mut Vec<Vec<char>>>,
    mut stats: Option<&mut (u64, u64)>, // (reactive_fill_cells, row_break_waste_cells)
) -> usize {
    for c in col_backticks.iter_mut() {
        *c = 0;
    }
    if width < 3 {
        return usize::MAX / 4;
    }
    let content_width = width - 2;

    let mut row_idx = 0usize;
    let mut pos = 0usize;
    let mut pad_idx = 0usize;
    let mut content: Vec<char> = if grid_out.is_some() {
        vec![' '; content_width]
    } else {
        Vec::new()
    };

    let mut i = 0usize;
    while i < tokens.len() {
        let is_ltr = row_idx % 2 == 0;

        match &tokens[i] {
            Tok::Bare(ch) => {
                let content_idx = if is_ltr { pos } else { content_width - 1 - pos };
                let column = content_idx + 1;
                if col_backticks[column] % 2 == 0 {
                    if grid_out.is_some() {
                        content[content_idx] = *ch;
                    }
                    pos += 1;
                    i += 1;
                } else {
                    if grid_out.is_some() {
                        content[content_idx] = ' ';
                    }
                    if let Some(s) = stats.as_deref_mut() {
                        s.0 += 1;
                    }
                    pos += 1;
                }
            }
            Tok::NumBacktick(digits) => {
                let pre_pad = *pre_pads.get(pad_idx).unwrap_or(&0) as usize;
                let pad = *pads.get(pad_idx).unwrap_or(&0) as usize;
                let base_len = digits.len() + 2;
                let token_len = base_len + pad;
                let span_len = pre_pad + token_len;

                if span_len > content_width {
                    // Degenerate: doesn't fit even on a fresh row. Drop
                    // the padding and place what we can.
                    let placed_len = base_len.min(content_width.saturating_sub(pos));
                    let start = if is_ltr { pos } else { 0 };
                    if placed_len > 0 {
                        col_backticks[start + 1] += 1;
                        col_backticks[start + placed_len] += 1;
                    }
                    if grid_out.is_some() {
                        let visual = build_visual(digits, 0, is_ltr);
                        for (k, ch) in visual.into_iter().enumerate() {
                            let idx = start + k;
                            if idx < content_width {
                                content[idx] = ch;
                            }
                        }
                    }
                    pad_idx += 1;
                    i += 1;
                    pos = content_width;
                } else if span_len <= content_width - pos {
                    let token_start = if is_ltr {
                        pos + pre_pad
                    } else {
                        content_width - pos - pre_pad - token_len
                    };
                    col_backticks[token_start + 1] += 1;
                    col_backticks[token_start + token_len] += 1;
                    if grid_out.is_some() {
                        let visual = build_visual(digits, pad, is_ltr);
                        for (k, ch) in visual.into_iter().enumerate() {
                            content[token_start + k] = ch;
                        }
                        if is_ltr {
                            for k in 0..pre_pad {
                                content[pos + k] = ' ';
                            }
                        } else {
                            for k in 0..pre_pad {
                                content[token_start + token_len + k] = ' ';
                            }
                        }
                    }
                    pos += span_len;
                    pad_idx += 1;
                    i += 1;
                } else {
                    if let Some(s) = stats.as_deref_mut() {
                        s.1 += (content_width - pos) as u64;
                    }
                    pos = content_width;
                }
            }
        }

        if pos >= content_width {
            if let Some(grid) = grid_out.as_deref_mut() {
                push_row(grid, &content, row_idx, width);
                for ch in content.iter_mut() {
                    *ch = ' ';
                }
            }
            row_idx += 1;
            pos = 0;
        }
    }

    if pos > 0 {
        if let Some(grid) = grid_out.as_deref_mut() {
            push_row(grid, &content, row_idx, width);
        }
        row_idx += 1;
    }

    row_idx
}

/// Construction heuristic. For each number token we jointly choose:
///   - `pre_pad`: filler spaces inserted *before* the token (shifts where
///     its opening backtick lands)
///   - `post_pad`: filler spaces inserted *inside*, before the closing
///     backtick (shifts where the closing backtick lands)
///
/// Every number token touches exactly two columns (open + close
/// backtick). Rather than just trying to dodge bad-parity columns for
/// the *following* run (which barely helps once that run gets long --
/// shifting a long run's start doesn't change its ~50% expected hit
/// rate against an effectively random parity pattern), we also prefer
/// pad choices where the touched columns are *already* odd-parity: that
/// flips them back to even ("healing" them) instead of flipping a fresh
/// even column to odd ("poisoning" it). Over ~1000 number tokens this
/// steadily drives down the fraction of poisoned columns, which is what
/// actually determines how often bare tokens need a reactive filler.
fn greedy_pads(tokens: &[Tok], width: usize, max_pre: u8, max_pad: u8) -> (Vec<u8>, Vec<u8>) {
    let n = num_token_count(tokens);
    let mut pre_pads = vec![0u8; n];
    let mut pads = vec![0u8; n];
    if width < 3 {
        return (pre_pads, pads);
    }
    let content_width = width - 2;

    let mut col_backticks = vec![0u32; width];
    let mut row_idx = 0usize;
    let mut pos = 0usize;
    let mut pad_idx = 0usize;

    let mut i = 0usize;
    while i < tokens.len() {
        let is_ltr = row_idx % 2 == 0;
        match &tokens[i] {
            Tok::Bare(_) => {
                let content_idx = if is_ltr { pos } else { content_width - 1 - pos };
                let column = content_idx + 1;
                pos += 1;
                if col_backticks[column] % 2 == 0 {
                    i += 1;
                }
            }
            Tok::NumBacktick(digits) => {
                let base_len = digits.len() + 2;

                let mut run_len = 0usize;
                while i + 1 + run_len < tokens.len()
                    && matches!(tokens[i + 1 + run_len], Tok::Bare(_))
                {
                    run_len += 1;
                    if run_len >= 64 {
                        break;
                    }
                }

                let mut best: Option<(i64, usize, u8, u8)> = None; // (score, total_pad, pre, post)
                for pre in 0..=max_pre {
                    for post in 0..=max_pad {
                        let token_len = base_len + post as usize;
                        let span = pre as usize + token_len;
                        if pos + span > content_width {
                            continue;
                        }
                        let token_start = if is_ltr {
                            pos + pre as usize
                        } else {
                            content_width - pos - pre as usize - token_len
                        };
                        let open_col = token_start + 1;
                        let close_col = token_start + token_len;
                        let heal = (col_backticks[open_col] % 2 != 0) as i64
                            + (col_backticks[close_col] % 2 != 0) as i64;

                        let next_pos = pos + span;
                        let mut conflicts = 0usize;
                        if next_pos < content_width {
                            let mut p = next_pos;
                            let mut checked = 0usize;
                            while p < content_width && checked < run_len {
                                let content_idx = if is_ltr { p } else { content_width - 1 - p };
                                let column = content_idx + 1;
                                if col_backticks[column] % 2 != 0 {
                                    conflicts += 1;
                                }
                                p += 1;
                                checked += 1;
                            }
                        }

                        let total_pad = pre as usize + post as usize;
                        // A heal is only worth paying pre_pad for if it's
                        // expected to save more future reactive-fill cells
                        // than it costs now. Weight = 1 (a heal saves
                        // ~1 future cell in expectation); pre_pad and
                        // near-term conflicts are certain/likely costs.
                        let score = conflicts as i64 + total_pad as i64 - heal * 2;
                        let cand = (score, total_pad, pre, post);
                        if best.map_or(true, |b| cand < b) {
                            best = Some(cand);
                        }
                    }
                }

                let (_, _, chosen_pre, chosen_post) = best.unwrap_or((0, 0, 0, 0));
                let token_len = base_len + chosen_post as usize;
                let span = chosen_pre as usize + token_len;

                if span <= content_width.saturating_sub(pos) {
                    let token_start = if is_ltr {
                        pos + chosen_pre as usize
                    } else {
                        content_width - pos - chosen_pre as usize - token_len
                    };
                    col_backticks[token_start + 1] += 1;
                    col_backticks[token_start + token_len] += 1;
                    pos += span;
                    pre_pads[pad_idx] = chosen_pre;
                    pads[pad_idx] = chosen_post;
                    pad_idx += 1;
                    i += 1;
                } else {
                    pos = content_width;
                }
            }
        }
        if pos >= content_width {
            row_idx += 1;
            pos = 0;
        }
    }
    (pre_pads, pads)
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E3779B97F4A7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn anneal(
    tokens: &[Tok],
    width: usize,
    init_pre_pads: Vec<u8>,
    init_pads: Vec<u8>,
    max_pre: u8,
    max_pad: u8,
    deadline: Instant,
    rng: &mut Rng,
) -> (Vec<u8>, Vec<u8>, usize) {
    let mut col_backticks = vec![0u32; width];
    let mut pre_pads = init_pre_pads;
    let mut pads = init_pads;
    let n = pads.len();
    let mut cur_height = run(
        tokens,
        &pre_pads,
        &pads,
        width,
        &mut col_backticks,
        None,
        None,
    );
    let mut best_pre_pads = pre_pads.clone();
    let mut best_pads = pads.clone();
    let mut best_height = cur_height;

    if n == 0 {
        return (pre_pads, pads, cur_height);
    }

    let t0 = 3.0_f64;
    let t1 = 0.03_f64;
    let start = Instant::now();
    let total = deadline
        .saturating_duration_since(start)
        .as_secs_f64()
        .max(0.001);

    let mut iter: u64 = 0;
    loop {
        iter += 1;
        if iter % 128 == 0 && Instant::now() >= deadline {
            break;
        }

        let frac = (start.elapsed().as_secs_f64() / total).min(1.0);
        let temp = t0 * (t1 / t0).powf(frac);

        let roll = rng.next_f64();

        if roll < 0.35 {
            // block move on `pads`
            let block_len = 4 + rng.next_usize(60);
            let start_i = rng.next_usize(n);
            let end_i = (start_i + block_len).min(n);
            let saved: Vec<u8> = pads[start_i..end_i].to_vec();
            for k in start_i..end_i {
                pads[k] = rng.next_usize(max_pad as usize + 1) as u8;
            }

            let new_height = run(
                tokens,
                &pre_pads,
                &pads,
                width,
                &mut col_backticks,
                None,
                None,
            );
            if accept_move(new_height, cur_height, temp, rng) {
                cur_height = new_height;
                if cur_height < best_height {
                    best_height = cur_height;
                    best_pads = pads.clone();
                    best_pre_pads = pre_pads.clone();
                }
            } else {
                pads[start_i..end_i].copy_from_slice(&saved);
            }
        } else if roll < 0.55 {
            // block move on `pre_pads`
            let block_len = 4 + rng.next_usize(60);
            let start_i = rng.next_usize(n);
            let end_i = (start_i + block_len).min(n);
            let saved: Vec<u8> = pre_pads[start_i..end_i].to_vec();
            for k in start_i..end_i {
                pre_pads[k] = rng.next_usize(max_pre as usize + 1) as u8;
            }

            let new_height = run(
                tokens,
                &pre_pads,
                &pads,
                width,
                &mut col_backticks,
                None,
                None,
            );
            if accept_move(new_height, cur_height, temp, rng) {
                cur_height = new_height;
                if cur_height < best_height {
                    best_height = cur_height;
                    best_pads = pads.clone();
                    best_pre_pads = pre_pads.clone();
                }
            } else {
                pre_pads[start_i..end_i].copy_from_slice(&saved);
            }
        } else if roll < 0.8 {
            // single-token move on `pads`
            let j = rng.next_usize(n);
            let old_val = pads[j];
            let new_val = rng.next_usize(max_pad as usize + 1) as u8;
            if new_val == old_val {
                continue;
            }
            pads[j] = new_val;

            let new_height = run(
                tokens,
                &pre_pads,
                &pads,
                width,
                &mut col_backticks,
                None,
                None,
            );
            if accept_move(new_height, cur_height, temp, rng) {
                cur_height = new_height;
                if cur_height < best_height {
                    best_height = cur_height;
                    best_pads = pads.clone();
                    best_pre_pads = pre_pads.clone();
                }
            } else {
                pads[j] = old_val;
            }
        } else {
            // single-token move on `pre_pads`
            let j = rng.next_usize(n);
            let old_val = pre_pads[j];
            let new_val = rng.next_usize(max_pre as usize + 1) as u8;
            if new_val == old_val {
                continue;
            }
            pre_pads[j] = new_val;

            let new_height = run(
                tokens,
                &pre_pads,
                &pads,
                width,
                &mut col_backticks,
                None,
                None,
            );
            if accept_move(new_height, cur_height, temp, rng) {
                cur_height = new_height;
                if cur_height < best_height {
                    best_height = cur_height;
                    best_pads = pads.clone();
                    best_pre_pads = pre_pads.clone();
                }
            } else {
                pre_pads[j] = old_val;
            }
        }
    }

    (best_pre_pads, best_pads, best_height)
}

fn accept_move(new_height: usize, cur_height: usize, temp: f64, rng: &mut Rng) -> bool {
    if new_height <= cur_height {
        true
    } else {
        let delta = new_height as f64 - cur_height as f64;
        rng.next_f64() < (-delta / temp.max(1e-9)).exp()
    }
}

fn search_best(tokens: &[Tok], total_budget: Duration) -> (usize, Vec<u8>, Vec<u8>, usize) {
    let max_pre: u8 = 2;
    let max_pad: u8 = 3;

    let total_chars: usize = tokens
        .iter()
        .map(|t| match t {
            Tok::NumBacktick(d) => d.len() + 2,
            Tok::Bare(_) => 1,
        })
        .sum();
    let ideal = (total_chars as f64).sqrt().round() as usize;
    let lo = ideal.saturating_sub(25).max(8);
    let hi = ideal + 35;

    let mut scored: Vec<(usize, usize, Vec<u8>, Vec<u8>, usize)> = Vec::new();
    for width in lo..=hi {
        let (pre_pads, pads) = greedy_pads(tokens, width, max_pre, max_pad);
        let mut cb = vec![0u32; width];
        let height = run(tokens, &pre_pads, &pads, width, &mut cb, None, None);
        let score = height.max(width + 3);
        scored.push((score, width, pre_pads, pads, height));
    }
    scored.sort_by_key(|x| x.0);
    scored.truncate(6);

    let mut rng = Rng::new(0xC0FFEE_u64);
    let per_candidate = total_budget / (scored.len() as u32).max(1);

    let mut best: Option<(usize, usize, Vec<u8>, Vec<u8>, usize)> = None;
    for (_, width, pre_pads0, pads0, _height0) in scored {
        let deadline = Instant::now() + per_candidate;
        let (pre_pads, pads, height) = anneal(
            tokens, width, pre_pads0, pads0, max_pre, max_pad, deadline, &mut rng,
        );
        let score = height.max(width + 3);
        eprintln!("  width={} height={} score={}", width, height, score);
        if best.as_ref().map_or(true, |b| score < b.0) {
            best = Some((score, width, pre_pads, pads, height));
        }
    }

    let (_, width, pre_pads, pads, height) = best.unwrap();
    (width, pre_pads, pads, height)
}

fn add_border(grid: &[String]) -> Vec<String> {
    let width = grid[0].len();
    let mut result = Vec::with_capacity(grid.len() + 2);
    result.push(format!("+{}+", "-".repeat(width)));
    for row in grid {
        result.push(format!("|{}|", row));
    }
    result.push(format!("+{}+", "-".repeat(width)));
    result
}
