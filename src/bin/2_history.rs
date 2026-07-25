fn main() {
    let s = r#"1996: Philadelphia, PA, USA "Optimality and inefficiency: What isn't a cost model of the lambda calculus?" (Julia Lawall and Harry Mairson); 1997: Amsterdam, Netherlands "Functional reactive animation" (Conal Elliott and Paul Hudak); 1998: Baltimore, MD, USA "Cayenne - a language with dependent types" (Lennart Augustsson); 1999: Paris, France "Haskell and XML: Generic combinators or type-based translation?" (Malcolm Wallace and Colin Runciman); 2000: Montreal, Canada "QuickCheck: a lightweight tool for random testing of Haskell programs" (Koen Claessen and John Hughes); 2001: Florence, Italy "Recursive Structures for Standard ML" (Claudio Russo); 2002: Pittsburgh, PA, USA "Contracts for higher-order functions" (Robert Findler and Matthias Felleisen); 2003: Uppsala, Sweden "MLF: Raising ML to the Power of System F" (Didier Le Botlan and Didier Remy); 2004: Snowbird, UT, USA "Scrap More Boilerplate: Reflection, Zips, and Generalised Casts" (Ralf Lammel and Simon Peyton Jones); 2005: Tallinn, Estonia "Associated Type Synonyms" (Manuel M. T. Chakravarty, Gabriele Keller, and Simon Peyton Jones); 2006: Portland, OR, USA "Simple unification-based type inference for GADTs" (Simon Peyton Jones, Dimitrios Vytiniotis, Stephanie Weirich, and Geoffrey Washburn); 2007: Freiburg, Germany "Ott: Effective Tool Support for the Working Semanticist" (Peter Sewell, Francesco Zappa Nardelli, Scott Owens, Gilles Peskine, Thomas Ridge, Susmit Sarkar, and Rok Strnisa); 2008: Victoria, BC, Canada "Parametric higher-order abstract syntax for mechanized semantics" (Adam Chlipala); 2009: Edinburgh, UK "Runtime Support for Multicore Haskell" (Simon Marlow, Simon Peyton Jones, and Satnam Singh); 2010: Baltimore, MD, USA "Abstracting abstract machines" (David Van Horn and Matthew Might); 2011: Tokyo, Japan "Frenetic: a network programming language" (Nate Foster, Rob Harrison, Michael Freedman, Christopher Monsanto, Jennifer Rexford, Alex Story, and David Walker); 2012: Copenhagen, Denmark "Addressing covert termination and timing channels in concurrent information flow systems" (Deian Stefan, Alejandro Russo, Pablo Buiras, Amit Levy, John C. Mitchell and David Mazieres); 2013: Boston, MA, USA "Handlers in Action" (Ohad Kammar, Sam Lindley, and Nicolas Oury); 2014: Gothenburg, Sweden "Refinement Types for Haskell" (Niki Vazou, Eric L. Seidel, Ranjit Jhala, Dimitrios Vytiniotis, and Simon Peyton-Jones); 2015: Vancouver, BC, Canada "1ML - core and modules united (F-ing first-class modules)" (Andreas Rossberg); 2016: Nara, Japan; 2017: Oxford, UK; 2018: St. Louis, MO, USA; 2019: Berlin, Germany; 2020: Jersey City, NJ, USA (virtual); 2021: Daejeon, South Korea (virtual); 2022: Ljubljana, Slovenia; 2023: Seattle, WA, USA; 2024: Milan, Italy; 2025: Singapore, Singapore; 2026: Indianapolis, IN, USA"#;

    let mut vec = vec![];
    let mut prev = None;
    for c in s.chars() {
        if prev != Some(c) {
            vec.push(format!("`{}`", c as u8));
            prev = Some(c);
        }
        vec.push("s".to_string());
    }

    let answer = solve(&vec);
    let answer = add_border(&answer);

    println!("{}", answer.join("\n"));
}

/// Lay `tokens` out on a boustrophedon (snake) grid of the given `width`.
///
/// Rules being enforced here:
/// - tokens (`` `123` `` and `s`) are atomic: they are never split across
///   two rows.
/// - the two border columns (0 and width-1) are reserved for the walker's
///   turning arrows; row 0's left border is `@` (the start), every other
///   left border is `>` (even/left-to-right rows) or `v` (odd/right-to-left
///   rows), and every right border is `v` (even rows) or `<` (odd rows).
///   That is exactly the pattern shown in the spec:
///     @----v
///     v----<
///     >----v
///     v----<
/// - number tokens on a right-to-left row are written reversed
///   (`` `123` `` becomes `` `321` `` on the page) so that the walker,
///   who is stepping right-to-left, still reads the digits `1`, `2`, `3`
///   in the correct order.
/// - backticks are interpreted vertically too, so before writing an `s`
///   into a column we check how many backticks have landed in that column
///   in the rows above. If that count is odd we are (as far as this
///   simplified check is concerned) still "inside" a vertical `` ` ``
///   literal at that column, so instead of `s` we leave a space there
///   (spaces are always ignored, per spec) and try to place the `s` in
///   the next free column of the same row instead.
fn build_snake(tokens: &[String], width: usize) -> Vec<String> {
    // Need at least a column on each side for the turning arrows, plus one
    // column of actual content.
    if width < 3 {
        return vec![" ".repeat(width)];
    }
    let content_width = width - 2;

    let mut rows: Vec<Vec<char>> = Vec::new();
    // Running count of `` ` `` characters seen so far in each column,
    // looking only at rows that have already been finalized (i.e. rows
    // above the one currently being built).
    let mut col_backticks: Vec<usize> = vec![0; width];

    let mut row_idx: usize = 0;
    let mut content: Vec<char> = vec![' '; content_width];
    // `pos` is the walker's *stepping order* within this row's content
    // area: 0 is the first content cell the walker steps on this row,
    // content_width - 1 is the last.
    let mut pos: usize = 0;

    let is_ltr = |row_idx: usize| row_idx % 2 == 0;

    // Safety valve: with the simplified per-column parity check it is
    // theoretically possible (mainly for very narrow grids) to never find
    // an even-parity column for a stray `s`. Bail out rather than loop
    // forever; `solve` will simply not pick such a narrow width.
    let max_rows = tokens.len() * 2 + 8;

    let mut i = 0usize;
    while i < tokens.len() {
        if row_idx > max_rows {
            break;
        }

        let token = &tokens[i];

        if token == "s" {
            // Map the current stepping position to a real column index.
            let content_idx = if is_ltr(row_idx) {
                pos
            } else {
                content_width - 1 - pos
            };
            let column = content_idx + 1;

            if col_backticks[column] % 2 == 0 {
                content[content_idx] = 's';
                pos += 1;
                i += 1;
            } else {
                // Can't place `s` here without landing inside an (as far
                // as we can simply tell) open vertical backtick literal.
                // Leave a space and try the next column of this row.
                content[content_idx] = ' ';
                pos += 1;
            }
        } else {
            // Number token, e.g. "`123`". Never split across rows.
            let token_len = token.chars().count();

            if token_len > content_width {
                // Degenerate case: the token can't even fit on a fresh
                // row of this width. Let it overflow into the current
                // row rather than looping forever; `solve` will reject
                // this width via the score anyway.
                let visual: Vec<char> = if is_ltr(row_idx) {
                    token.chars().collect()
                } else {
                    token.chars().rev().collect()
                };
                let start = if is_ltr(row_idx) { pos } else { 0 };
                for (k, ch) in visual.into_iter().enumerate() {
                    if start + k < content.len() {
                        content[start + k] = ch;
                    }
                }
                i += 1;
                pos = content_width;
            } else if token_len <= content_width - pos {
                let visual: Vec<char> = if is_ltr(row_idx) {
                    token.chars().collect()
                } else {
                    token.chars().rev().collect()
                };
                let start_content_idx = if is_ltr(row_idx) {
                    pos
                } else {
                    content_width - pos - token_len
                };
                for (k, ch) in visual.into_iter().enumerate() {
                    content[start_content_idx + k] = ch;
                }
                pos += token_len;
                i += 1;
            } else {
                // Doesn't fit in what's left of this row: pad the rest of
                // the row with spaces (already the default) and move on
                // to the next row, without consuming the token.
                pos = content_width;
            }
        }

        if pos >= content_width {
            finalize_row(&mut rows, &content, row_idx, width, &mut col_backticks);
            row_idx += 1;
            content = vec![' '; content_width];
            pos = 0;
        }
    }

    // Flush a final partially-filled row, if any.
    if pos > 0 {
        finalize_row(&mut rows, &content, row_idx, width, &mut col_backticks);
    }

    rows.into_iter().map(|r| r.into_iter().collect()).collect()
}

/// Turn a finished content buffer into a full row (with border arrows) and
/// push it onto `rows`, updating the per-column backtick counters.
fn finalize_row(
    rows: &mut Vec<Vec<char>>,
    content: &[char],
    row_idx: usize,
    width: usize,
    col_backticks: &mut Vec<usize>,
) {
    let is_ltr = row_idx % 2 == 0;

    let mut full_row = vec![' '; width];
    full_row[1..1 + content.len()].copy_from_slice(content);

    full_row[0] = if row_idx == 0 {
        '@'
    } else if is_ltr {
        '>'
    } else {
        'v'
    };
    full_row[width - 1] = if is_ltr { 'v' } else { '<' };

    for (col, ch) in full_row.iter().enumerate() {
        if *ch == '`' {
            col_backticks[col] += 1;
        }
    }

    rows.push(full_row);
}

fn solve(tokens: &[String]) -> Vec<String> {
    let mut best = None;
    let mut best_score = usize::MAX;

    // try widths and pick the one that minimizes max(height, width)
    for width in 8..=300 {
        let grid = build_snake(tokens, width);

        let height = grid.len();
        let score = height.max(width + 3);

        if score < best_score {
            best_score = score;
            best = Some(grid);
        }
    }

    best.unwrap()
}

fn add_border(grid: &[String]) -> Vec<String> {
    let width = grid[0].len();

    let mut result = Vec::with_capacity(grid.len() + 2);

    // top
    result.push(format!("+{}+", "-".repeat(width)));

    // left/right
    for row in grid {
        result.push(format!("|{}|", row));
    }

    // bottom
    result.push(format!("+{}+", "-".repeat(width)));

    result
}
