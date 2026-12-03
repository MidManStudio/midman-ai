// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "families.rs"
// ============================================================================
//! The families of functions the in-house corpus is made of.
//!
//! A family is a function that takes the seeded choices ([`Gen`]) and returns one function (or
//! a helper and the function that calls it) with its checks. Inside a family, the same
//! function can be written in two to four styles (a loop, an iterator chain, a call of a
//! standard method), and the comment says in words what the function does. The expected
//! values in the checks are worked out here, in the program, with its own arithmetic and
//! string methods, not copied from the generated text, so a template that writes the wrong
//! operator is found when the text is compiled and run.

use crate::synth::{is_signed, Func, Gen, NUM};

/// A family and whether it is held back from the training files.
pub struct Family {
    /// The name in reports.
    pub name: &'static str,
    /// The kind of function: `number`, `slice`, `text`, `option` or `helper`. A document draws
    /// a kind first (by [`GROUP_WEIGHTS`]) and then a family of that kind, so that a kind
    /// with few possible functions is not crowded out by one with many.
    pub group: &'static str,
    /// Held-out families appear only in the held-out set of unseen families.
    pub held_out: bool,
    /// Makes the family's function (or functions).
    pub make: fn(&mut Gen) -> Vec<Func>,
}

/// How likely each kind of family is to be drawn, in parts of a hundred.
pub const GROUP_WEIGHTS: [(&str, usize); 5] =
    [("number", 31), ("slice", 31), ("text", 22), ("option", 8), ("helper", 8)];

/// Replaces `$A`, `$B`, ... in the template by the values.
fn tpl(template: &str, pairs: &[(char, &str)]) -> String {
    let mut out = template.to_string();
    for (key, value) in pairs {
        out = out.replace(&format!("${key}"), value);
    }
    out
}

fn mk(
    family: &'static str,
    comment: String,
    name: &str,
    params: String,
    ret: &str,
    body: String,
    tests: Vec<String>,
) -> Func {
    Func { family, comment, name: name.to_string(), params, ret: ret.to_string(), body, tests }
}

fn eq(name: &str, args: &[String], want: &str) -> String {
    format!("assert_eq!({name}({}), {want});", args.join(", "))
}

fn joined(v: &[i64]) -> String {
    v.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")
}

/// A slice literal as an argument.
fn lit(v: &[i64]) -> String {
    if v.is_empty() {
        "&[]".to_string()
    } else {
        format!("&[{}]", joined(v))
    }
}

/// A vector literal as an expected value.
fn vecl(v: &[i64], t: &str) -> String {
    if v.is_empty() {
        format!("Vec::<{t}>::new()")
    } else {
        format!("vec![{}]", joined(v))
    }
}

fn q(s: &str) -> String {
    format!("\"{s}\"")
}

fn opt<T: ToString>(v: Option<T>) -> String {
    match v {
        Some(x) => format!("Some({})", x.to_string()),
        None => "None".to_string(),
    }
}

fn stems(g: &mut Gen, list: &[String]) -> String {
    let refs: Vec<&str> = list.iter().map(String::as_str).collect();
    g.fname(&refs)
}

// ---------------------------------------------------------------------------------------
// Numbers

fn affine(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let x = g.num_name();
    let (k, c) = (g.range(2, 9), g.range(1, 9));
    let style = g.below(3);
    let (ks, cs) = (k.to_string(), c.to_string());
    let pairs = [('X', x), ('K', ks.as_str()), ('C', cs.as_str())];
    let body = tpl(["$X * $K + $C", "$K * $X + $C", "$X * $K - $C"][style], &pairs);
    let comment = tpl(
        match (style, g.below(2)) {
            (2, 0) => "Returns $X times $K, minus $C.",
            (2, _) => "Multiplies $X by $K and subtracts $C.",
            (_, 0) => "Returns $X times $K, plus $C.",
            (_, _) => "Multiplies $X by $K and adds $C.",
        },
        &pairs,
    );
    let name = g.fname(&["scale_and_shift", "affine", "linear", "stretch", "transform"]);
    let tests = g
        .values(3, 5, 40)
        .into_iter()
        .map(|v| {
            let want = if style == 2 { v * k - c } else { v * k + c };
            eq(&name, &[v.to_string()], &want.to_string())
        })
        .collect();
    vec![mk("affine", comment, &name, format!("{x}: {t}"), t, body, tests)]
}

fn combine(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let n = g.distinct(&NUM, 3);
    let (a, b, c) = (n[0], n[1], n[2]);
    let style = g.below(4);
    let pairs = [('A', a), ('B', b), ('C', c)];
    let body =
        tpl(["($A + $B) * $C", "$A * $B + $C", "$A * $B - $C", "$A + $B * $C"][style], &pairs);
    let comment = tpl(
        [
            "Adds $A and $B, then multiplies the sum by $C.",
            "Multiplies $A by $B and adds $C.",
            "Multiplies $A by $B and subtracts $C.",
            "Returns $A plus the product of $B and $C.",
        ][style],
        &pairs,
    );
    let name = g.fname(&["combine", "mix", "compute", "calc", "blend"]);
    let mut tests = Vec::new();
    for _ in 0..3 {
        let (x, y, z) = (g.range(5, 20), g.range(5, 20), g.range(1, 9));
        let want = match style {
            0 => (x + y) * z,
            1 => x * y + z,
            2 => x * y - z,
            _ => x + y * z,
        };
        tests.push(eq(&name, &[x.to_string(), y.to_string(), z.to_string()], &want.to_string()));
    }
    vec![mk("combine", comment, &name, format!("{a}: {t}, {b}: {t}, {c}: {t}"), t, body, tests)]
}

fn abs_diff(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let n = g.distinct(&NUM, 2);
    let (a, b) = (n[0], n[1]);
    let style = if is_signed(t) { *g.pick(&[0usize, 1, 3]) } else { *g.pick(&[0usize, 1, 2]) };
    let pairs = [('A', a), ('B', b)];
    let body = tpl(
        [
            "if $A > $B {\n    $A - $B\n} else {\n    $B - $A\n}",
            "if $A >= $B {\n    $A - $B\n} else {\n    $B - $A\n}",
            "$A.abs_diff($B)",
            "($A - $B).abs()",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the distance between $A and $B.",
            "Returns how far apart $A and $B are.",
            "Returns the absolute difference of $A and $B.",
        ]),
        &pairs,
    );
    let name = g.fname(&["distance", "abs_diff", "gap", "difference", "spread"]);
    let tests = (0..3)
        .map(|_| {
            let (x, y) = (g.range(0, 40), g.range(0, 40));
            eq(&name, &[x.to_string(), y.to_string()], &(x - y).abs().to_string())
        })
        .collect();
    vec![mk("abs_diff", comment, &name, format!("{a}: {t}, {b}: {t}"), t, body, tests)]
}

fn extreme3(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let n = g.distinct(&NUM, 3);
    let (a, b, c) = (n[0], n[1], n[2]);
    let max = g.chance(50);
    let style = g.below(3);
    let (m, op, word) = if max { ("max", ">=", "largest") } else { ("min", "<=", "smallest") };
    let pairs = [('A', a), ('B', b), ('C', c), ('M', m), ('O', op), ('W', word)];
    let body = tpl(
        [
            "$A.$M($B).$M($C)",
            "std::cmp::$M($A, std::cmp::$M($B, $C))",
            "if $A $O $B && $A $O $C {\n    $A\n} else if $B $O $C {\n    $B\n} else {\n    $C\n}",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the $W of $A, $B and $C.",
            "Finds the $W of the three numbers $A, $B and $C.",
        ]),
        &pairs,
    );
    let name = if max {
        g.fname(&["max_of_three", "largest_of_three", "biggest", "max3"])
    } else {
        g.fname(&["min_of_three", "smallest_of_three", "lowest", "min3"])
    };
    let lo = if is_signed(t) { -9 } else { 0 };
    let tests = (0..3)
        .map(|_| {
            let v = g.values(3, lo, 30);
            let want = if max { v.iter().max() } else { v.iter().min() };
            let args: Vec<String> = v.iter().map(i64::to_string).collect();
            eq(&name, &args, &want.map_or(String::new(), i64::to_string))
        })
        .collect();
    vec![mk("extreme3", comment, &name, format!("{a}: {t}, {b}: {t}, {c}: {t}"), t, body, tests)]
}

fn sign(g: &mut Gen) -> Vec<Func> {
    let t = g.signed();
    let x = g.num_name();
    let style = g.below(2);
    let pairs = [('X', x)];
    let (body, ret) = if style == 0 {
        (tpl("if $X > 0 {\n    1\n} else if $X < 0 {\n    -1\n} else {\n    0\n}", &pairs), "i32")
    } else {
        (tpl("$X.signum()", &pairs), t)
    };
    let comment = tpl(
        g.say(&[
            "Returns -1, 0 or 1 for a negative, zero or positive $X.",
            "Returns the sign of $X: -1, 0 or 1.",
        ]),
        &pairs,
    );
    let name = g.fname(&["sign", "signum", "sign_of", "direction"]);
    let tests = [g.range(-20, -1), 0, g.range(1, 20)]
        .into_iter()
        .map(|v| eq(&name, &[v.to_string()], &v.signum().to_string()))
        .collect();
    vec![mk("sign", comment, &name, format!("{x}: {t}"), ret, body, tests)]
}

fn in_range(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let x = g.num_name();
    let (lo_name, hi_name) = *g.pick(&[
        ("low", "high"),
        ("min", "max"),
        ("start", "end"),
        ("lo", "hi"),
        ("lower", "upper"),
    ]);
    let inclusive = g.chance(60);
    let style = g.below(2);
    let pairs = [('X', x), ('L', lo_name), ('H', hi_name)];
    let body = tpl(
        match (inclusive, style) {
            (true, 0) => "$X >= $L && $X <= $H",
            (true, _) => "($L..=$H).contains(&$X)",
            (false, 0) => "$X >= $L && $X < $H",
            (false, _) => "($L..$H).contains(&$X)",
        },
        &pairs,
    );
    let comment = tpl(
        if inclusive {
            g.say(&[
                "Returns true if $X is between $L and $H, both included.",
                "Checks whether $X lies in the range from $L to $H, inclusive.",
            ])
        } else {
            g.say(&[
                "Returns true if $X is at least $L and below $H.",
                "Checks whether $X lies in the range from $L up to, but not including, $H.",
            ])
        },
        &pairs,
    );
    let name = g.fname(&["in_range", "is_between", "within", "contains_value", "fits"]);
    let lo = g.range(5, 20);
    let hi = lo + g.range(3, 20);
    let tests = [lo - 1, lo, (lo + hi) / 2, hi, hi + 1]
        .into_iter()
        .map(|v| {
            let want = if inclusive { v >= lo && v <= hi } else { v >= lo && v < hi };
            eq(&name, &[v.to_string(), lo.to_string(), hi.to_string()], &want.to_string())
        })
        .collect();
    vec![mk(
        "in_range",
        comment,
        &name,
        format!("{x}: {t}, {lo_name}: {t}, {hi_name}: {t}"),
        "bool",
        body,
        tests,
    )]
}

fn divisible(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let n = g.num_name();
    if g.chance(50) {
        let k = g.range(3, 10);
        let ks = k.to_string();
        let pairs = [('N', n), ('K', ks.as_str())];
        let list = [
            format!("is_divisible_by_{k}"),
            format!("divisible_by_{k}"),
            format!("is_multiple_of_{k}"),
        ];
        let name = stems(g, &list);
        let comment = tpl(
            g.say(&[
                "Returns true if $N is divisible by $K.",
                "Checks whether $N is a multiple of $K.",
            ]),
            &pairs,
        );
        let tests = g
            .values(4, 0, 60)
            .into_iter()
            .map(|v| eq(&name, &[v.to_string()], &(v % k == 0).to_string()))
            .collect();
        vec![mk(
            "divisible",
            comment,
            &name,
            format!("{n}: {t}"),
            "bool",
            tpl("$N % $K == 0", &pairs),
            tests,
        )]
    } else {
        let d = *g.pick(&["d", "divisor", "by", "k"]);
        let pairs = [('N', n), ('D', d)];
        let name = g.fname(&["is_divisible", "divides_evenly", "is_multiple", "has_no_remainder"]);
        let comment = tpl(
            g.say(&[
                "Returns true if $N is divisible by $D.",
                "Checks whether $D divides $N evenly.",
            ]),
            &pairs,
        );
        let tests = (0..4)
            .map(|_| {
                let (v, w) = (g.range(0, 60), g.range(2, 9));
                eq(&name, &[v.to_string(), w.to_string()], &(v % w == 0).to_string())
            })
            .collect();
        vec![mk(
            "divisible",
            comment,
            &name,
            format!("{n}: {t}, {d}: {t}"),
            "bool",
            tpl("$N % $D == 0", &pairs),
            tests,
        )]
    }
}

fn digit_sum(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let x = g.num_name();
    let style = g.below(2);
    let pairs = [('X', x), ('T', t)];
    let (params, body) = if style == 0 {
        (
            format!("mut {x}: {t}"),
            tpl("let mut total = 0;\nwhile $X > 0 {\n    total += $X % 10;\n    $X /= 10;\n}\ntotal", &pairs),
        )
    } else {
        (format!("{x}: {t}"), tpl("$X.to_string().bytes().map(|b| (b - b'0') as $T).sum()", &pairs))
    };
    let comment = tpl(
        g.say(&["Returns the sum of the digits of $X.", "Adds up the decimal digits of $X."]),
        &pairs,
    );
    let name = g.fname(&["digit_sum", "sum_of_digits", "add_digits", "digits_total"]);
    let tests = [0, g.range(1, 9), g.range(10, 999), g.range(1000, 99999)]
        .into_iter()
        .map(|v| {
            let sum: i64 = v.to_string().bytes().map(|b| i64::from(b - b'0')).sum();
            eq(&name, &[v.to_string()], &sum.to_string())
        })
        .collect();
    vec![mk("digit_sum", comment, &name, params, t, body, tests)]
}

fn count_digits(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let x = g.num_name();
    let style = g.below(2);
    let pairs = [('X', x)];
    let (params, body) = if style == 0 {
        (format!("{x}: {t}"), tpl("$X.to_string().len()", &pairs))
    } else {
        (
            format!("mut {x}: {t}"),
            tpl(
                "let mut count = 1;\nwhile $X >= 10 {\n    $X /= 10;\n    count += 1;\n}\ncount",
                &pairs,
            ),
        )
    };
    let comment = tpl(
        g.say(&["Returns how many digits $X has.", "Counts the decimal digits in $X."]),
        &pairs,
    );
    let name = g.fname(&["count_digits", "digit_count", "num_digits", "how_many_digits"]);
    let tests = [0, g.range(1, 9), g.range(10, 99), g.range(100, 99999)]
        .into_iter()
        .map(|v| eq(&name, &[v.to_string()], &v.to_string().len().to_string()))
        .collect();
    vec![mk("count_digits", comment, &name, params, "usize", body, tests)]
}

fn power(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let base = *g.pick(&["base", "x", "b", "n"]);
    let exp = *g.pick(&["exp", "power", "e", "times", "k"]);
    let style = g.below(3);
    let pairs = [('B', base), ('E', exp)];
    let body = tpl(
        [
            "let mut result = 1;\nfor _ in 0..$E {\n    result *= $B;\n}\nresult",
            "$B.pow($E)",
            "(0..$E).fold(1, |acc, _| acc * $B)",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Raises $B to the power $E.", "Returns $B multiplied by itself $E times."]),
        &pairs,
    );
    let name = g.fname(&["power", "raise", "int_pow", "pow_of", "exponent"]);
    let tests = (0..3)
        .map(|_| {
            let (b, e) = (g.range(2, 9), g.range(0, 8));
            eq(&name, &[b.to_string(), e.to_string()], &b.pow(e as u32).to_string())
        })
        .collect();
    vec![mk("power", comment, &name, format!("{base}: {t}, {exp}: u32"), t, body, tests)]
}

fn gcd_host(a: i64, b: i64) -> i64 {
    if b == 0 {
        a
    } else {
        gcd_host(b, a % b)
    }
}

fn gcd(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let n = g.distinct(&NUM, 2);
    let (a, b) = (n[0], n[1]);
    let name = g.fname(&["gcd", "greatest_common_divisor", "common_divisor", "gcd_of"]);
    let pairs = [('A', a), ('B', b), ('F', name.as_str())];
    let recursive = g.chance(40);
    let (params, body) = if recursive {
        (
            format!("{a}: {t}, {b}: {t}"),
            tpl("if $B == 0 {\n    $A\n} else {\n    $F($B, $A % $B)\n}", &pairs),
        )
    } else {
        (
            format!("mut {a}: {t}, mut {b}: {t}"),
            tpl("while $B != 0 {\n    let t = $B;\n    $B = $A % $B;\n    $A = t;\n}\n$A", &pairs),
        )
    };
    let comment = tpl(
        g.say(&[
            "Returns the greatest common divisor of $A and $B.",
            "Finds the largest number that divides both $A and $B.",
        ]),
        &pairs,
    );
    let tests = (0..3)
        .map(|_| {
            let (x, y) = (g.range(1, 60), g.range(1, 60));
            eq(&name, &[x.to_string(), y.to_string()], &gcd_host(x, y).to_string())
        })
        .collect();
    vec![mk("gcd", comment, &name, params, t, body, tests)]
}

fn triangular(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let n = g.num_name();
    let style = g.below(3);
    let pairs = [('N', n)];
    let body = tpl(
        [
            "(1..=$N).sum()",
            "$N * ($N + 1) / 2",
            "let mut total = 0;\nfor i in 1..=$N {\n    total += i;\n}\ntotal",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Returns the sum of the whole numbers from 1 to $N.", "Adds 1 + 2 + ... + $N."]),
        &pairs,
    );
    let name = g.fname(&["triangular", "sum_to", "sum_up_to", "sum_of_first"]);
    let tests = [0, g.range(1, 9), g.range(10, 99)]
        .into_iter()
        .map(|v| eq(&name, &[v.to_string()], &(v * (v + 1) / 2).to_string()))
        .collect();
    vec![mk("triangular", comment, &name, format!("{n}: {t}"), t, body, tests)]
}

fn collatz(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let n = g.num_name();
    let pairs = [('N', n)];
    let body = tpl(
        "let mut steps = 0;\nwhile $N != 1 {\n    $N = if $N % 2 == 0 {\n        $N / 2\n    } else {\n        3 * $N + 1\n    };\n    steps += 1;\n}\nsteps",
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Counts the steps the Collatz sequence takes to get from $N to 1.",
            "Returns how many Collatz steps (halve if even, else triple and add one) lead from $N to 1.",
        ]),
        &pairs,
    );
    let name = g.fname(&["collatz_steps", "steps_to_one", "collatz", "count_steps"]);
    let tests = [1, g.range(2, 12), g.range(13, 40)]
        .into_iter()
        .map(|v| {
            let (mut x, mut steps) = (v, 0);
            while x != 1 {
                x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 };
                steps += 1;
            }
            eq(&name, &[v.to_string()], &steps.to_string())
        })
        .collect();
    vec![mk("collatz", comment, &name, format!("mut {n}: {t}"), "u32", body, tests)]
}

fn is_prime_host(n: i64) -> bool {
    n >= 2 && (2..n).all(|d| n % d != 0)
}

fn is_prime(g: &mut Gen) -> Vec<Func> {
    let t = *g.pick(&["u32", "u64"]);
    let n = g.num_name();
    let style = g.below(2);
    let pairs = [('N', n)];
    let body = tpl(
        [
            "if $N < 2 {\n    return false;\n}\nlet mut i = 2;\nwhile i * i <= $N {\n    if $N % i == 0 {\n        return false;\n    }\n    i += 1;\n}\ntrue",
            "$N >= 2 && (2..$N).all(|d| $N % d != 0)",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Returns true if $N is a prime number.", "Checks whether $N is prime."]),
        &pairs,
    );
    let name = g.fname(&["is_prime", "prime", "check_prime", "is_prime_number"]);
    let tests = g
        .values(5, 0, 50)
        .into_iter()
        .map(|v| eq(&name, &[v.to_string()], &is_prime_host(v).to_string()))
        .collect();
    vec![mk("is_prime", comment, &name, format!("{n}: {t}"), "bool", body, tests)]
}

fn fizz_word(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let n = g.num_name();
    let d1 = g.range(2, 4);
    let d2 = d1 + g.range(1, 3);
    let (w1, w2, w12) = *g.pick(&[
        ("fizz", "buzz", "fizzbuzz"),
        ("red", "blue", "purple"),
        ("tick", "tock", "ticktock"),
        ("low", "high", "both"),
    ]);
    let other = *g.pick(&["none", "other", "plain", "neither"]);
    let (ds1, ds2, dp) = (d1.to_string(), d2.to_string(), (d1 * d2).to_string());
    let pairs = [
        ('N', n),
        ('P', dp.as_str()),
        ('D', ds1.as_str()),
        ('E', ds2.as_str()),
        ('A', w1),
        ('B', w2),
        ('C', w12),
        ('Z', other),
    ];
    let body = tpl(
        "if $N % $P == 0 {\n    \"$C\"\n} else if $N % $D == 0 {\n    \"$A\"\n} else if $N % $E == 0 {\n    \"$B\"\n} else {\n    \"$Z\"\n}",
        &pairs,
    );
    let comment =
        tpl("Returns a word for $N depending on whether it is a multiple of $D or $E.", &pairs);
    let name = g.fname(&["classify", "word_for", "label", "describe", "tag"]);
    let mut inputs = vec![d1 * d2, d1, d2];
    inputs.extend(g.values(3, 1, 40));
    let tests = inputs
        .into_iter()
        .map(|v| {
            let want = if v % (d1 * d2) == 0 {
                w12
            } else if v % d1 == 0 {
                w1
            } else if v % d2 == 0 {
                w2
            } else {
                other
            };
            eq(&name, &[v.to_string()], &q(want))
        })
        .collect();
    vec![mk("fizz_word", comment, &name, format!("{n}: {t}"), "&'static str", body, tests)]
}

fn sat_sub(g: &mut Gen) -> Vec<Func> {
    let t = g.unsigned();
    let n = g.distinct(&NUM, 2);
    let (a, b) = (n[0], n[1]);
    let style = g.below(2);
    let pairs = [('A', a), ('B', b)];
    let body = tpl(
        ["if $A > $B {\n    $A - $B\n} else {\n    0\n}", "$A.saturating_sub($B)"][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Subtracts $B from $A, stopping at zero.",
            "Returns $A minus $B, or 0 if that would be negative.",
        ]),
        &pairs,
    );
    let name = g.fname(&["sat_sub", "subtract_floor", "diff_or_zero", "clamped_diff"]);
    let tests = (0..3)
        .map(|_| {
            let (x, y) = (g.range(0, 30), g.range(0, 30));
            eq(&name, &[x.to_string(), y.to_string()], &(x - y).max(0).to_string())
        })
        .collect();
    vec![mk("sat_sub", comment, &name, format!("{a}: {t}, {b}: {t}"), t, body, tests)]
}

fn pair_ops(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let n = g.distinct(&NUM, 2);
    let (a, b) = (n[0], n[1]);
    let kind = g.below(4);
    let pairs = [('A', a), ('B', b)];
    match kind {
        0 => {
            let (u, ulit): (&str, [&str; 2]) =
                if g.chance(50) { ("bool", ["true", "false"]) } else { ("char", ["'a'", "'z'"]) };
            let name = g.fname(&["swap", "flip", "reverse_pair", "swapped"]);
            let comment = tpl("Returns the pair with $A and $B swapped.", &pairs);
            let tests = (0..2)
                .map(|i| {
                    let v = g.range(0, 30);
                    eq(&name, &[v.to_string(), ulit[i].to_string()], &format!("({}, {v})", ulit[i]))
                })
                .collect();
            vec![mk(
                "pair_ops",
                comment,
                &name,
                format!("{a}: {t}, {b}: {u}"),
                &format!("({u}, {t})"),
                tpl("($B, $A)", &pairs),
                tests,
            )]
        }
        1 | 2 => {
            let (body, comment, name_list) = if kind == 1 {
                (
                    "($A + $B, $A * $B)",
                    "Returns the sum and the product of $A and $B.",
                    ["sum_and_product", "sum_product", "add_and_multiply"],
                )
            } else {
                (
                    "($A.min($B), $A.max($B))",
                    "Returns the smaller and the larger of $A and $B, in that order.",
                    ["min_and_max", "ordered", "sort_pair"],
                )
            };
            let name = g.fname(&name_list);
            let tests = (0..3)
                .map(|_| {
                    let (x, y) = (g.range(0, 30), g.range(0, 30));
                    let want = if kind == 1 {
                        format!("({}, {})", x + y, x * y)
                    } else {
                        format!("({}, {})", x.min(y), x.max(y))
                    };
                    eq(&name, &[x.to_string(), y.to_string()], &want)
                })
                .collect();
            vec![mk(
                "pair_ops",
                tpl(comment, &pairs),
                &name,
                format!("{a}: {t}, {b}: {t}"),
                &format!("({t}, {t})"),
                tpl(body, &pairs),
                tests,
            )]
        }
        _ => {
            let name = g.fname(&["div_rem", "quotient_remainder", "divide", "split_division"]);
            let comment =
                tpl("Returns the quotient and the remainder of $A divided by $B.", &pairs);
            let tests = (0..3)
                .map(|_| {
                    let (x, y) = (g.range(0, 60), g.range(1, 9));
                    eq(&name, &[x.to_string(), y.to_string()], &format!("({}, {})", x / y, x % y))
                })
                .collect();
            vec![mk(
                "pair_ops",
                comment,
                &name,
                format!("{a}: {t}, {b}: {t}"),
                &format!("({t}, {t})"),
                tpl("($A / $B, $A % $B)", &pairs),
                tests,
            )]
        }
    }
}

// ---------------------------------------------------------------------------------------
// Slices

type Pred = (&'static str, &'static str, fn(i64, i64) -> bool);

/// Conditions on a number `v` (and a constant), with a description for the comment.
const PREDS: [Pred; 8] = [
    ("v > $K", "greater than $K", |v, k| v > k),
    ("v < $K", "less than $K", |v, k| v < k),
    ("v >= $K", "at least $K", |v, k| v >= k),
    ("v == $K", "equal to $K", |v, k| v == k),
    ("v != $K", "different from $K", |v, k| v != k),
    ("v % 2 == 0", "even", |v, _| v % 2 == 0),
    ("v % 2 != 0", "odd", |v, _| v % 2 != 0),
    ("v % $K == 0", "divisible by $K", |v, k| v % k == 0),
];

fn pred(g: &mut Gen) -> (Pred, i64) {
    (*g.pick(&PREDS), g.range(2, 12))
}

fn sum_slice(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let style = g.below(4);
    let pairs = [('V', v)];
    let body = tpl(
        [
            "$V.iter().sum()",
            "let mut total = 0;\nfor v in $V {\n    total += v;\n}\ntotal",
            "let mut total = 0;\nfor &v in $V {\n    total += v;\n}\ntotal",
            "$V.iter().fold(0, |acc, v| acc + v)",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Adds up the numbers in $V.", "Returns the total of all the numbers in $V."]),
        &pairs,
    );
    let name = g.fname(&["total", "sum_all", "add_up", "sum_values", "grand_total"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 6);
            eq(&name, &[lit(&l)], &l.iter().sum::<i64>().to_string())
        })
        .collect();
    vec![mk("sum_slice", comment, &name, format!("{v}: &[{t}]"), t, body, tests)]
}

fn count_where(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let ((code, desc, f), k) = pred(g);
    let ks = k.to_string();
    let style = g.below(3);
    let p = tpl(code, &[('K', ks.as_str())]);
    let pairs = [('V', v), ('P', p.as_str())];
    let body = tpl(
        [
            "$V.iter().filter(|&&v| $P).count()",
            "let mut count = 0;\nfor &v in $V {\n    if $P {\n        count += 1;\n    }\n}\ncount",
            "$V.iter().copied().filter(|&v| $P).count()",
        ][style],
        &pairs,
    );
    let comment = tpl(
        "Counts how many numbers in $V are $D.",
        &[('V', v), ('D', tpl(desc, &[('K', ks.as_str())]).as_str())],
    );
    let name = g.fname(&["count_matching", "count_where", "how_many", "count_if", "tally"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 7);
            eq(&name, &[lit(&l)], &l.iter().filter(|&&x| f(x, k)).count().to_string())
        })
        .collect();
    vec![mk("count_where", comment, &name, format!("{v}: &[{t}]"), "usize", body, tests)]
}

fn extreme_slice(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let max = g.chance(50);
    let style = g.below(3);
    let (m, o, word) = if max { ("max", ">", "largest") } else { ("min", "<", "smallest") };
    let pairs = [('V', v), ('M', m), ('O', o), ('W', word)];
    let body = tpl(
        [
            "$V.iter().copied().$M()",
            "$V.iter().$M().copied()",
            "let mut best = *$V.first()?;\nfor &v in $V {\n    if v $O best {\n        best = v;\n    }\n}\nSome(best)",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the $W number in $V, or None if it is empty.",
            "Finds the $W value of $V.",
        ]),
        &pairs,
    );
    let name = if max {
        g.fname(&["largest", "max_value", "find_max", "biggest", "maximum"])
    } else {
        g.fname(&["smallest_value", "min_value", "find_min", "minimum", "lowest"])
    };
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 6);
            let want = if max { l.iter().max() } else { l.iter().min() };
            eq(&name, &[lit(&l)], &opt(want.copied()))
        })
        .collect();
    vec![mk(
        "extreme_slice",
        comment,
        &name,
        format!("{v}: &[{t}]"),
        &format!("Option<{t}>"),
        body,
        tests,
    )]
}

fn contains(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let target = *g.pick(&["target", "needle", "wanted", "key", "item"]);
    let style = g.below(3);
    let pairs = [('V', v), ('T', target)];
    let body = tpl(
        [
            "$V.contains(&$T)",
            "$V.iter().any(|&v| v == $T)",
            "for &v in $V {\n    if v == $T {\n        return true;\n    }\n}\nfalse",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Returns true if $V contains $T.", "Checks whether $T appears in $V."]),
        &pairs,
    );
    let name = g.fname(&["has_value", "contains_value", "includes", "is_present", "find_any"]);
    let tests = (0..4)
        .map(|_| {
            let l = g.nums(t, 0, 6);
            let x = g.range(0, 30);
            eq(&name, &[lit(&l), x.to_string()], &l.contains(&x).to_string())
        })
        .collect();
    vec![mk("contains", comment, &name, format!("{v}: &[{t}], {target}: {t}"), "bool", body, tests)]
}

fn position_of(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let target = *g.pick(&["target", "needle", "wanted", "key", "item"]);
    let style = g.below(2);
    let pairs = [('V', v), ('T', target)];
    let body = tpl(
        [
            "$V.iter().position(|&v| v == $T)",
            "for (i, &v) in $V.iter().enumerate() {\n    if v == $T {\n        return Some(i);\n    }\n}\nNone",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the index of the first $T in $V, if any.",
            "Finds where $T first appears in $V.",
        ]),
        &pairs,
    );
    let name = g.fname(&["index_of", "position_of", "find_index", "locate", "first_index"]);
    let tests = (0..4)
        .map(|_| {
            let l = g.nums(t, 0, 6);
            let x = g.range(0, 30);
            eq(&name, &[lit(&l), x.to_string()], &opt(l.iter().position(|&e| e == x)))
        })
        .collect();
    vec![mk(
        "position_of",
        comment,
        &name,
        format!("{v}: &[{t}], {target}: {t}"),
        "Option<usize>",
        body,
        tests,
    )]
}

fn map_each(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let k = g.range(2, 9);
    let ks = k.to_string();
    let signed = is_signed(t);
    let op = g.below(if signed { 4 } else { 3 });
    let (expr, desc): (&str, &str) = [
        ("v + $K", "$K added to every number"),
        ("v * $K", "every number multiplied by $K"),
        ("v * v", "every number squared"),
        ("v - $K", "$K subtracted from every number"),
    ][op];
    let style = g.below(3);
    let e = tpl(expr, &[('K', ks.as_str())]);
    let pairs = [('V', v), ('E', e.as_str())];
    let body = tpl(
        [
            "$V.iter().map(|&v| $E).collect()",
            "let mut out = Vec::new();\nfor &v in $V {\n    out.push($E);\n}\nout",
            "$V.iter().map(|v| $E).collect()",
        ][style],
        &pairs,
    );
    let comment = tpl(
        "Returns a vector made from $V with $D.",
        &[('V', v), ('D', tpl(desc, &[('K', ks.as_str())]).as_str())],
    );
    let name = g.fname(&["transform_all", "map_values", "apply_to_each", "convert", "rewrite"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 5);
            let out: Vec<i64> = l
                .iter()
                .map(|&x| match op {
                    0 => x + k,
                    1 => x * k,
                    2 => x * x,
                    _ => x - k,
                })
                .collect();
            eq(&name, &[lit(&l)], &vecl(&out, t))
        })
        .collect();
    vec![mk("map_each", comment, &name, format!("{v}: &[{t}]"), &format!("Vec<{t}>"), body, tests)]
}

fn keep_if(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let ((code, desc, f), k) = pred(g);
    let ks = k.to_string();
    let style = g.below(3);
    let p = tpl(code, &[('K', ks.as_str())]);
    let pairs = [('V', v), ('P', p.as_str())];
    let body = tpl(
        [
            "$V.iter().copied().filter(|&v| $P).collect()",
            "$V.iter().filter(|&&v| $P).cloned().collect()",
            "let mut out = Vec::new();\nfor &v in $V {\n    if $P {\n        out.push(v);\n    }\n}\nout",
        ][style],
        &pairs,
    );
    let comment = tpl(
        "Returns the numbers in $V that are $D.",
        &[('V', v), ('D', tpl(desc, &[('K', ks.as_str())]).as_str())],
    );
    let name = g.fname(&["keep_matching", "filter_values", "select", "only_those", "keep_if"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 7);
            let out: Vec<i64> = l.iter().copied().filter(|&x| f(x, k)).collect();
            eq(&name, &[lit(&l)], &vecl(&out, t))
        })
        .collect();
    vec![mk("keep_if", comment, &name, format!("{v}: &[{t}]"), &format!("Vec<{t}>"), body, tests)]
}

fn dot(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let n = g.distinct(&crate::synth::SLICES, 2);
    let (a, b) = (n[0], n[1]);
    let style = g.below(2);
    let pairs = [('A', a), ('B', b)];
    let body = tpl(
        [
            "$A.iter().zip($B.iter()).map(|(x, y)| x * y).sum()",
            "let mut total = 0;\nfor i in 0..$A.len() {\n    total += $A[i] * $B[i];\n}\ntotal",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the dot product of $A and $B.",
            "Multiplies $A and $B element by element and adds the products.",
        ]),
        &pairs,
    );
    let name = g.fname(&["dot", "dot_product", "inner_product", "multiply_and_sum"]);
    let tests = (0..3)
        .map(|_| {
            let x = g.nums(t, 0, 5);
            let y: Vec<i64> =
                x.iter().map(|_| g.range(if is_signed(t) { -9 } else { 0 }, 30)).collect();
            let want: i64 = x.iter().zip(&y).map(|(p, q)| p * q).sum();
            eq(&name, &[lit(&x), lit(&y)], &want.to_string())
        })
        .collect();
    vec![mk("dot", comment, &name, format!("{a}: &[{t}], {b}: &[{t}]"), t, body, tests)]
}

fn is_sorted(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let strict = g.chance(30);
    let style = g.below(2);
    let (op, bad) = if strict { ("<", ">=") } else { ("<=", ">") };
    let pairs = [('V', v), ('O', op), ('X', bad)];
    let body = tpl(
        [
            "$V.windows(2).all(|w| w[0] $O w[1])",
            "for i in 1..$V.len() {\n    if $V[i - 1] $X $V[i] {\n        return false;\n    }\n}\ntrue",
        ][style],
        &pairs,
    );
    let comment = tpl(
        if strict {
            "Returns true if the numbers in $V are strictly increasing."
        } else {
            "Returns true if the numbers in $V never decrease."
        },
        &pairs,
    );
    let name =
        g.fname(&["is_sorted", "is_ascending", "in_order", "never_decreases", "is_increasing"]);
    let tests = (0..4)
        .map(|_| {
            let mut l = g.nums(t, 0, 5);
            if g.chance(50) {
                l.sort_unstable();
            }
            let want = l.windows(2).all(|w| if strict { w[0] < w[1] } else { w[0] <= w[1] });
            eq(&name, &[lit(&l)], &want.to_string())
        })
        .collect();
    vec![mk("is_sorted", comment, &name, format!("{v}: &[{t}]"), "bool", body, tests)]
}

fn prefix_sums(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let style = g.below(2);
    let pairs = [('V', v)];
    let body = tpl(
        [
            "let mut out = Vec::new();\nlet mut total = 0;\nfor &v in $V {\n    total += v;\n    out.push(total);\n}\nout",
            "$V.iter().scan(0, |acc, &v| {\n    *acc += v;\n    Some(*acc)\n}).collect()",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the running totals of $V.",
            "Returns a vector whose i-th number is the sum of the first i + 1 numbers of $V.",
        ]),
        &pairs,
    );
    let name =
        g.fname(&["running_total", "prefix_sums", "cumulative", "accumulate", "totals_so_far"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 5);
            let mut total = 0;
            let out: Vec<i64> = l
                .iter()
                .map(|&x| {
                    total += x;
                    total
                })
                .collect();
            eq(&name, &[lit(&l)], &vecl(&out, t))
        })
        .collect();
    vec![mk(
        "prefix_sums",
        comment,
        &name,
        format!("{v}: &[{t}]"),
        &format!("Vec<{t}>"),
        body,
        tests,
    )]
}

fn reversed(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let style = g.below(3);
    let pairs = [('V', v)];
    let body = tpl(
        [
            "$V.iter().rev().copied().collect()",
            "let mut out = $V.to_vec();\nout.reverse();\nout",
            "let mut out = Vec::new();\nfor &v in $V.iter().rev() {\n    out.push(v);\n}\nout",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Returns the numbers of $V in reverse order.", "Makes a reversed copy of $V."]),
        &pairs,
    );
    let name = g.fname(&["reversed", "backwards", "flip_order", "reverse_copy", "in_reverse"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 6);
            let mut out = l.clone();
            out.reverse();
            eq(&name, &[lit(&l)], &vecl(&out, t))
        })
        .collect();
    vec![mk("reversed", comment, &name, format!("{v}: &[{t}]"), &format!("Vec<{t}>"), body, tests)]
}

fn first_and_last(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let style = g.below(2);
    let pairs = [('V', v)];
    let body = tpl(
        [
            "Some((*$V.first()?, *$V.last()?))",
            "if $V.is_empty() {\n    None\n} else {\n    Some(($V[0], $V[$V.len() - 1]))\n}",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the first and the last number of $V, or None if it is empty.",
            "Gets both ends of $V.",
        ]),
        &pairs,
    );
    let name = g.fname(&["ends", "first_and_last", "both_ends", "bounds", "edges"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 5);
            let want = match (l.first(), l.last()) {
                (Some(a), Some(b)) => format!("Some(({a}, {b}))"),
                _ => "None".to_string(),
            };
            eq(&name, &[lit(&l)], &want)
        })
        .collect();
    vec![mk(
        "first_and_last",
        comment,
        &name,
        format!("{v}: &[{t}]"),
        &format!("Option<({t}, {t})>"),
        body,
        tests,
    )]
}

fn range_of(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let style = g.below(2);
    let pairs = [('V', v)];
    let body = tpl(
        [
            "$V.iter().max().unwrap() - $V.iter().min().unwrap()",
            "let max = *$V.iter().max().unwrap();\nlet min = *$V.iter().min().unwrap();\nmax - min",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&["Returns the difference between the largest and the smallest number in $V (which is not empty).", "Returns the spread of $V: its maximum minus its minimum."]),
        &pairs,
    );
    let name = g.fname(&["spread", "range_of", "max_minus_min", "value_range", "extent"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 1, 6);
            let want = l.iter().max().copied().unwrap_or(0) - l.iter().min().copied().unwrap_or(0);
            eq(&name, &[lit(&l)], &want.to_string())
        })
        .collect();
    vec![mk("range_of", comment, &name, format!("{v}: &[{t}]"), t, body, tests)]
}

fn average(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let pairs = [('V', v), ('T', t)];
    let body = tpl(
        "if $V.is_empty() {\n    return 0.0;\n}\n$V.iter().sum::<$T>() as f64 / $V.len() as f64",
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the average of the numbers in $V, or 0.0 if it is empty.",
            "Computes the mean of $V as a float.",
        ]),
        &pairs,
    );
    let name = g.fname(&["average", "mean", "avg", "average_of", "mean_value"]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 5);
            let want =
                if l.is_empty() { 0.0 } else { l.iter().sum::<i64>() as f64 / l.len() as f64 };
            format!("assert!(({name}({}) - {want:?}).abs() < 1e-9);", lit(&l))
        })
        .collect();
    vec![mk("average", comment, &name, format!("{v}: &[{t}]"), "f64", body, tests)]
}

// ---------------------------------------------------------------------------------------
// Text

fn count_vowels(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let style = g.below(3);
    let pairs = [('S', s)];
    let lower_only = style == 0;
    let body = tpl(
        [
            "$S.chars().filter(|c| \"aeiou\".contains(*c)).count()",
            "$S.chars().filter(|c| matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u')).count()",
            "let mut count = 0;\nfor c in $S.chars() {\n    if matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u') {\n        count += 1;\n    }\n}\ncount",
        ][style],
        &pairs,
    );
    let comment = tpl(
        if lower_only {
            g.say(&[
                "Counts the lowercase vowels a, e, i, o and u in $S.",
                "Returns the number of lowercase vowels (a, e, i, o, u) in $S.",
                "Counts how many of the characters of $S are one of aeiou.",
            ])
        } else {
            g.say(&[
                "Counts the vowels in $S, ignoring case.",
                "Returns how many vowels $S contains, whatever their case.",
                "Counts the letters a, e, i, o and u in $S, in upper or lower case.",
            ])
        },
        &pairs,
    );
    let name = g.fname(&[
        "count_vowels",
        "vowel_count",
        "how_many_vowels",
        "vowels_in",
        "vowel_total",
        "num_vowels",
        "total_vowels",
        "vowels_of",
    ]);
    let tests = (0..3)
        .map(|_| {
            let w = if g.chance(50) { g.word() } else { g.phrase() };
            let n = w
                .chars()
                .filter(|c| {
                    let c = if lower_only { *c } else { c.to_ascii_lowercase() };
                    "aeiou".contains(c)
                })
                .count();
            eq(&name, &[q(w)], &n.to_string())
        })
        .collect();
    vec![mk("count_vowels", comment, &name, format!("{s}: &str"), "usize", body, tests)]
}

fn change_case(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    type Op = (&'static str, &'static str, fn(&str) -> String);
    let ops: [Op; 7] = [
        ("to_uppercase()", "Returns $S in upper case.", |x| x.to_uppercase()),
        ("to_lowercase()", "Returns $S in lower case.", |x| x.to_lowercase()),
        ("to_ascii_uppercase()", "Returns $S with its ASCII letters in upper case.", |x| {
            x.to_ascii_uppercase()
        }),
        ("trim().to_string()", "Returns $S without the spaces at its ends.", |x| {
            x.trim().to_string()
        }),
        ("trim_start().to_string()", "Returns $S without the spaces at its start.", |x| {
            x.trim_start().to_string()
        }),
        ("to_ascii_lowercase()", "Returns $S with its ASCII letters in lower case.", |x| {
            x.to_ascii_lowercase()
        }),
        ("trim_end().to_string()", "Returns $S without the spaces at its end.", |x| {
            x.trim_end().to_string()
        }),
    ];
    let (method, text, f) = *g.pick(&ops);
    let pairs = [('S', s)];
    let body = format!("{s}.{method}");
    let comment = tpl(text, &pairs);
    let name = g.fname(&[
        "convert",
        "normalize",
        "change_case",
        "clean",
        "rewrite",
        "to_new_case",
        "transform",
        "process",
        "adjust",
    ]);
    let tests = (0..3)
        .map(|_| {
            let w = if g.chance(50) { g.word() } else { g.phrase() };
            eq(&name, &[q(w)], &q(&f(w)))
        })
        .collect();
    vec![mk("change_case", comment, &name, format!("{s}: &str"), "String", body, tests)]
}

fn repeat_text(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let n = *g.pick(&["times", "count", "n", "reps"]);
    let style = g.below(2);
    let pairs = [('S', s), ('N', n)];
    let body = tpl(
        [
            "$S.repeat($N)",
            "let mut out = String::new();\nfor _ in 0..$N {\n    out.push_str($S);\n}\nout",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns $S repeated $N times.",
            "Repeats $S $N times and returns the result.",
            "Builds a string that holds $S $N times in a row.",
            "Concatenates $N copies of $S.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "repeat_text",
        "repeated",
        "echo",
        "multiply_text",
        "stutter",
        "repeat_string",
        "times_over",
        "replicate",
        "copies_of",
    ]);
    let tests = (0..3)
        .map(|_| {
            let w = g.word();
            let k = g.range(0, 4) as usize;
            eq(&name, &[q(w), k.to_string()], &q(&w.repeat(k)))
        })
        .collect();
    vec![mk("repeat_text", comment, &name, format!("{s}: &str, {n}: usize"), "String", body, tests)]
}

fn word_count(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let style = g.below(2);
    let pairs = [('S', s)];
    let body = tpl(
        ["$S.split_whitespace().count()", "$S.split(' ').filter(|w| !w.is_empty()).count()"][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Counts the words in $S.",
            "Returns how many words $S has, where words are separated by spaces.",
            "Returns the number of words in $S.",
            "Counts the space-separated words of $S.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "word_count",
        "count_words",
        "number_of_words",
        "words_in",
        "num_words",
        "words_total",
        "total_words",
        "size_in_words",
    ]);
    let tests = (0..3)
        .map(|_| {
            let w = g.phrase();
            eq(&name, &[q(w)], &w.split_whitespace().count().to_string())
        })
        .collect();
    vec![mk("word_count", comment, &name, format!("{s}: &str"), "usize", body, tests)]
}

fn all_digits(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let style = g.below(3);
    let pairs = [('S', s)];
    let body = tpl(
        [
            "!$S.is_empty() && $S.chars().all(|c| c.is_ascii_digit())",
            "$S.chars().all(|c| c.is_ascii_digit()) && !$S.is_empty()",
            "if $S.is_empty() {\n    return false;\n}\nfor c in $S.chars() {\n    if !c.is_ascii_digit() {\n        return false;\n    }\n}\ntrue",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns true if $S is not empty and has only digits.",
            "Checks that $S is made only of the digits 0 to 9.",
            "Returns true if every character of $S is a digit and $S is not empty.",
            "Tells whether $S is a non-empty string of digits.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "all_digits",
        "is_numeric",
        "only_digits",
        "is_number_text",
        "digits_only",
        "is_all_digits",
        "looks_numeric",
        "only_numbers",
        "contains_only_digits",
    ]);
    let tests = ["12345", "12a45", "", "007", "4 5", "x"]
        .iter()
        .take(4 + g.below(2))
        .map(|w| {
            eq(
                &name,
                &[q(w)],
                &(!w.is_empty() && w.chars().all(|c| c.is_ascii_digit())).to_string(),
            )
        })
        .collect();
    vec![mk("all_digits", comment, &name, format!("{s}: &str"), "bool", body, tests)]
}

fn join_with(g: &mut Gen) -> Vec<Func> {
    let n = g.distinct(&["left", "right", "first", "second", "head", "tail", "a", "b"], 2);
    let (a, b) = (n[0], n[1]);
    let sep = *g.pick(&["sep", "separator", "glue", "delimiter"]);
    let style = g.below(4);
    let pairs = [('A', a), ('B', b), ('P', sep)];
    let body = tpl(
        [
            "format!(\"{}{}{}\", $A, $P, $B)",
            "[$A, $B].join($P)",
            "let mut out = String::from($A);\nout.push_str($P);\nout.push_str($B);\nout",
            "$A.to_string() + $P + $B",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Joins $A and $B with $P between them.",
            "Returns $A, then $P, then $B as one string.",
            "Returns $A and $B separated by $P.",
            "Concatenates $A and $B, putting $P between them.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "join_with",
        "glue",
        "combine_text",
        "concat_with",
        "link",
        "join_text",
        "merge",
        "connect",
        "stitch",
    ]);
    let tests = (0..3)
        .map(|_| {
            let (x, y) = (g.word(), g.word());
            let s = *g.pick(&["-", ", ", "/", " and ", ""]);
            eq(&name, &[q(x), q(y), q(s)], &q(&format!("{x}{s}{y}")))
        })
        .collect();
    vec![mk(
        "join_with",
        comment,
        &name,
        format!("{a}: &str, {b}: &str, {sep}: &str"),
        "String",
        body,
        tests,
    )]
}

fn nth_char(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let i = *g.pick(&["index", "i", "pos", "at"]);
    let style = g.below(2);
    let pairs = [('S', s), ('I', i)];
    let body = tpl(
        [
            "$S.chars().nth($I)",
            "for (idx, c) in $S.chars().enumerate() {\n    if idx == $I {\n        return Some(c);\n    }\n}\nNone",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the character of $S at position $I, if there is one.",
            "Gets the $I-th character of $S (counting from 0), or None.",
            "Returns Some(character) at index $I of $S, or None.",
            "Looks up the character of $S at position $I.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "nth_char",
        "char_at",
        "character_at",
        "get_char",
        "letter_at",
        "char_at_index",
        "get_nth",
        "pick_char",
        "nth_letter",
    ]);
    let tests = (0..4)
        .map(|_| {
            let w = g.phrase();
            let k = g.range(0, 12) as usize;
            let want = match w.chars().nth(k) {
                Some(c) => format!("Some('{c}')"),
                None => "None".to_string(),
            };
            eq(&name, &[q(w), k.to_string()], &want)
        })
        .collect();
    vec![mk(
        "nth_char",
        comment,
        &name,
        format!("{s}: &str, {i}: usize"),
        "Option<char>",
        body,
        tests,
    )]
}

fn first_word(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let style = g.below(2);
    let pairs = [('S', s)];
    let body = tpl(
        [
            "$S.split_whitespace().next().unwrap_or(\"\")",
            "$S.trim().split(' ').next().unwrap_or(\"\")",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the first word of $S, or an empty string.",
            "Gets the word at the start of $S.",
            "Returns the first whitespace-separated word of $S.",
            "Extracts the first word from $S, or an empty string if there is none.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "first_word",
        "head_word",
        "leading_word",
        "opening_word",
        "get_first_word",
        "initial_word",
        "word_one",
        "first_token",
    ]);
    let tests = (0..3)
        .map(|_| {
            let w = g.phrase();
            let want = if style == 0 {
                w.split_whitespace().next().unwrap_or("")
            } else {
                w.trim().split(' ').next().unwrap_or("")
            };
            eq(&name, &[q(w)], &q(want))
        })
        .collect();
    vec![mk("first_word", comment, &name, format!("{s}: &str"), "&str", body, tests)]
}

fn starts_upper(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let style = g.below(3);
    let pairs = [('S', s)];
    let body = tpl(
        [
            "$S.chars().next().map_or(false, |c| c.is_uppercase())",
            "matches!($S.chars().next(), Some(c) if c.is_uppercase())",
            "$S.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns true if $S starts with an uppercase letter.",
            "Checks whether the first character of $S is a capital.",
            "Returns true if the first letter of $S is uppercase.",
            "Tells whether $S begins with a capital letter.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "starts_upper",
        "is_capitalized",
        "begins_with_capital",
        "has_capital_start",
        "starts_with_capital",
        "first_is_upper",
        "capital_first",
        "is_title_case_start",
    ]);
    let tests = (0..4)
        .map(|_| {
            let w = if g.chance(50) { g.word() } else { g.phrase() };
            eq(&name, &[q(w)], &w.chars().next().is_some_and(char::is_uppercase).to_string())
        })
        .collect();
    vec![mk("starts_upper", comment, &name, format!("{s}: &str"), "bool", body, tests)]
}

fn reverse_words(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let style = g.below(2);
    let pairs = [('S', s)];
    let body = tpl(
        [
            "$S.split_whitespace().rev().collect::<Vec<&str>>().join(\" \")",
            "let mut words: Vec<&str> = $S.split_whitespace().collect();\nwords.reverse();\nwords.join(\" \")",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Returns the words of $S in reverse order, separated by single spaces.",
            "Reverses the order of the words in $S.",
            "Returns $S with its words in the opposite order.",
            "Writes the words of $S in reverse, joined by single spaces.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "reverse_words",
        "words_backwards",
        "flip_words",
        "word_order_reversed",
        "flip_word_order",
        "reverse_sentence",
        "words_reversed",
        "backwards_words",
    ]);
    let tests = (0..3)
        .map(|_| {
            let w = g.phrase();
            let mut words: Vec<&str> = w.split_whitespace().collect();
            words.reverse();
            eq(&name, &[q(w)], &q(&words.join(" ")))
        })
        .collect();
    vec![mk("reverse_words", comment, &name, format!("{s}: &str"), "String", body, tests)]
}

// ---------------------------------------------------------------------------------------
// Options and results

fn safe_div(g: &mut Gen) -> Vec<Func> {
    let t = g.signed();
    let n = g.distinct(&NUM, 2);
    let (a, b) = (n[0], n[1]);
    let style = g.below(3);
    let pairs = [('A', a), ('B', b)];
    let body = tpl(
        [
            "if $B == 0 {\n    None\n} else {\n    Some($A / $B)\n}",
            "$A.checked_div($B)",
            "match $B {\n    0 => None,\n    _ => Some($A / $B),\n}",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Divides $A by $B, or returns None if $B is zero.",
            "Returns $A / $B, unless $B is zero.",
            "Returns Some($A / $B), or None when $B is 0.",
            "Divides $A by $B, giving None for a zero divisor.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "safe_div",
        "divide",
        "checked_divide",
        "try_div",
        "div_or_none",
        "div_checked",
        "maybe_div",
        "quotient",
        "divide_if_possible",
    ]);
    let tests = (0..4)
        .map(|i| {
            let (x, y) = (g.range(-30, 30), if i == 0 { 0 } else { g.range(-5, 5) });
            let want = if y == 0 { None } else { Some(x / y) };
            eq(&name, &[x.to_string(), y.to_string()], &opt(want))
        })
        .collect();
    vec![mk(
        "safe_div",
        comment,
        &name,
        format!("{a}: {t}, {b}: {t}"),
        &format!("Option<{t}>"),
        body,
        tests,
    )]
}

fn parse_or(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let d = *g.pick(&["default", "fallback", "otherwise", "or_else"]);
    let style = g.below(3);
    let pairs = [('S', s), ('D', d)];
    let body = tpl(
        [
            "$S.parse().unwrap_or($D)",
            "$S.trim().parse::<i32>().unwrap_or($D)",
            "match $S.parse::<i32>() {\n    Ok(n) => n,\n    Err(_) => $D,\n}",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Parses $S as a number, or returns $D if that fails.",
            "Returns the number written in $S, or $D if it is not one.",
            "Converts $S to a number, using $D when it cannot be parsed.",
            "Returns the integer in $S, or $D if $S is not an integer.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "parse_or",
        "to_number",
        "number_or",
        "read_int",
        "parse_with_default",
        "parse_int_or",
        "int_or",
        "to_i32_or",
        "read_number_or",
    ]);
    let tests = (0..4)
        .map(|_| {
            let w = *g.pick(&["42", "-7", "abc", "", "3.5", "100", " 8 "]);
            let dv = g.range(0, 9);
            let parsed = if style == 1 { w.trim().parse::<i32>() } else { w.parse::<i32>() };
            let want = i64::from(parsed.unwrap_or(dv as i32));
            eq(&name, &[q(w), dv.to_string()], &want.to_string())
        })
        .collect();
    vec![mk("parse_or", comment, &name, format!("{s}: &str, {d}: i32"), "i32", body, tests)]
}

fn first_where(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let ((code, desc, f), k) = pred(g);
    let ks = k.to_string();
    let style = g.below(2);
    let p = tpl(code, &[('K', ks.as_str())]);
    let pairs = [('V', v), ('P', p.as_str())];
    let body = tpl(
        [
            "$V.iter().copied().find(|&v| $P)",
            "for &v in $V {\n    if $P {\n        return Some(v);\n    }\n}\nNone",
        ][style],
        &pairs,
    );
    let desc = tpl(desc, &[('K', ks.as_str())]);
    let comment = tpl(
        g.say(&[
            "Returns the first number in $V that is $D, if there is one.",
            "Finds the first number in $V that is $D.",
            "Returns the first entry of $V that is $D, or None.",
        ]),
        &[('V', v), ('D', desc.as_str())],
    );
    let name = g.fname(&[
        "first_match",
        "find_first",
        "first_where",
        "first_such",
        "look_for",
        "find_first_match",
        "first_hit",
        "earliest",
        "pick_first",
    ]);
    let tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 7);
            eq(&name, &[lit(&l)], &opt(l.iter().copied().find(|&x| f(x, k))))
        })
        .collect();
    vec![mk(
        "first_where",
        comment,
        &name,
        format!("{v}: &[{t}]"),
        &format!("Option<{t}>"),
        body,
        tests,
    )]
}

fn checked_add8(g: &mut Gen) -> Vec<Func> {
    let n = g.distinct(&NUM, 2);
    let (a, b) = (n[0], n[1]);
    let style = g.below(2);
    let pairs = [('A', a), ('B', b)];
    let body = tpl(
        [
            "$A.checked_add($B)",
            "let sum = $A as u16 + $B as u16;\nif sum > 255 {\n    None\n} else {\n    Some(sum as u8)\n}",
        ][style],
        &pairs,
    );
    let comment = tpl(
        g.say(&[
            "Adds $A and $B, or returns None if the sum does not fit in a u8.",
            "Returns $A + $B, unless it overflows.",
            "Returns Some(sum) of $A and $B, or None if it exceeds 255.",
            "Adds the two bytes $A and $B, giving None on overflow.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "add_u8",
        "checked_sum",
        "try_add",
        "add_or_none",
        "safe_add",
        "add_bytes",
        "sum_u8",
        "add_without_overflow",
        "add_checked",
    ]);
    let tests = [(200, 100), (100, 100), (255, 0), (g.range(0, 255), g.range(0, 255))]
        .into_iter()
        .map(|(x, y)| {
            let want = if x + y > 255 { None } else { Some(x + y) };
            eq(&name, &[x.to_string(), y.to_string()], &opt(want))
        })
        .collect();
    vec![mk("checked_add8", comment, &name, format!("{a}: u8, {b}: u8"), "Option<u8>", body, tests)]
}

fn result_parse(g: &mut Gen) -> Vec<Func> {
    let s = g.text_name();
    let pairs = [('S', s)];
    let body = tpl("$S.trim().parse::<i32>().map_err(|_| format!(\"bad number: {}\", $S))", &pairs);
    let comment = tpl(
        g.say(&[
            "Parses $S as a number, or returns an error message that names the text.",
            "Turns $S into a number; the error says which text was bad.",
            "Returns the number in $S, or an error that says which text could not be read.",
            "Parses $S; on failure the error holds the message bad number: followed by the text.",
        ]),
        &pairs,
    );
    let name = g.fname(&[
        "parse_number",
        "read_number",
        "to_int",
        "parse_checked",
        "number_from",
        "parse_or_error",
        "number_or_error",
        "read_checked",
        "try_parse",
    ]);
    let tests = (0..4)
        .map(|_| {
            let w = *g.pick(&["42", "-7", "abc", "", "3.5", " 8 ", "x"]);
            let want = match w.trim().parse::<i32>() {
                Ok(n) => format!("Ok({n})"),
                Err(_) => format!("Err(\"bad number: {w}\".to_string())"),
            };
            eq(&name, &[q(w)], &want)
        })
        .collect();
    vec![mk(
        "result_parse",
        comment,
        &name,
        format!("{s}: &str"),
        "Result<i32, String>",
        body,
        tests,
    )]
}

// ---------------------------------------------------------------------------------------
// A helper and the function that calls it

fn with_helper_count(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let k = g.range(3, 20);
    let ks = k.to_string();
    let (hs, ms) = *g.pick(&[
        ("is_big", "count_big"),
        ("is_large", "count_large"),
        ("is_high", "count_high"),
        ("is_over_limit", "count_over_limit"),
        ("exceeds_limit", "count_exceeding"),
    ]);
    let (helper, main) = (g.fname(&[hs]), g.fname(&[ms]));
    let x = g.num_name();
    let style = g.below(2);
    let hp = [('X', x), ('K', ks.as_str())];
    let mp = [('V', v), ('H', helper.as_str())];
    let body = tpl(
        [
            "$V.iter().filter(|&&v| $H(v)).count()",
            "let mut count = 0;\nfor &v in $V {\n    if $H(v) {\n        count += 1;\n    }\n}\ncount",
        ][style],
        &mp,
    );
    let help_tests = (0..3)
        .map(|_| {
            let x = g.range(0, 30);
            eq(&helper, &[x.to_string()], &(x > k).to_string())
        })
        .collect();
    let main_tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 6);
            eq(&main, &[lit(&l)], &l.iter().filter(|&&e| e > k).count().to_string())
        })
        .collect();
    vec![
        mk(
            "with_helper_count",
            tpl("Returns true if $X is greater than $K.", &hp),
            &helper,
            format!("{x}: {t}"),
            "bool",
            tpl("$X > $K", &hp),
            help_tests,
        ),
        mk(
            "with_helper_count",
            tpl("Counts the numbers in $V that $H accepts.", &mp),
            &main,
            format!("{v}: &[{t}]"),
            "usize",
            body,
            main_tests,
        ),
    ]
}

fn with_helper_map(g: &mut Gen) -> Vec<Func> {
    let t = g.signed();
    let v = g.slice_name();
    type Op = (&'static str, &'static str, &'static str, &'static str, fn(i64) -> i64);
    let ops: [Op; 5] = [
        ("double", "double_all", "$X * 2", "Returns $X doubled.", |x| x * 2),
        ("triple", "triple_all", "$X * 3", "Returns $X tripled.", |x| x * 3),
        ("bump", "bump_all", "$X + 1", "Returns $X plus one.", |x| x + 1),
        ("add_ten", "add_ten_to_all", "$X + 10", "Returns $X plus ten.", |x| x + 10),
        ("halve", "halve_all", "$X / 2", "Returns half of $X, rounded toward zero.", |x| x / 2),
    ];
    let (hs, ms, expr, help_comment, f) = *g.pick(&ops);
    let (helper, main) = (g.fname(&[hs]), g.fname(&[ms]));
    let x = g.num_name();
    let mode = g.below(3);
    let hp = [('X', x)];
    let mp = [('V', v), ('H', helper.as_str())];
    let body = tpl(
        [
            "$V.iter().map(|&v| $H(v)).collect()",
            "$V.iter().map(|&v| $H(v)).sum()",
            "let mut out = Vec::new();\nfor &v in $V {\n    out.push($H(v));\n}\nout",
        ][mode],
        &mp,
    );
    let (ret, comment) = if mode == 1 {
        (t.to_string(), "Returns the total of $H applied to every number in $V.")
    } else {
        (format!("Vec<{t}>"), "Applies $H to every number in $V and returns the results.")
    };
    let help_tests = (0..3)
        .map(|_| {
            let n = g.range(-9, 30);
            eq(&helper, &[n.to_string()], &f(n).to_string())
        })
        .collect();
    let main_tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 5);
            let mapped: Vec<i64> = l.iter().map(|&e| f(e)).collect();
            let want =
                if mode == 1 { mapped.iter().sum::<i64>().to_string() } else { vecl(&mapped, t) };
            eq(&main, &[lit(&l)], &want)
        })
        .collect();
    vec![
        mk(
            "with_helper_map",
            tpl(help_comment, &hp),
            &helper,
            format!("{x}: {t}"),
            t,
            tpl(expr, &hp),
            help_tests,
        ),
        mk(
            "with_helper_map",
            tpl(comment, &mp),
            &main,
            format!("{v}: &[{t}]"),
            &ret,
            body,
            main_tests,
        ),
    ]
}

fn with_helper_filter(g: &mut Gen) -> Vec<Func> {
    let t = g.int();
    let v = g.slice_name();
    let k = g.range(3, 20);
    let ks = k.to_string();
    let (hs, ms, op) = *g.pick(&[
        ("is_small", "keep_small", "<"),
        ("is_low", "keep_low", "<"),
        ("is_large", "keep_large", ">"),
        ("is_high", "keep_high", ">"),
    ]);
    let (helper, main) = (g.fname(&[hs]), g.fname(&[ms]));
    let x = g.num_name();
    let style = g.below(2);
    let word = if op == "<" { "less" } else { "greater" };
    let hp = [('X', x), ('K', ks.as_str()), ('O', op), ('W', word)];
    let mp = [('V', v), ('H', helper.as_str())];
    let body = tpl(
        [
            "$V.iter().copied().filter(|&v| $H(v)).collect()",
            "let mut out = Vec::new();\nfor &v in $V {\n    if $H(v) {\n        out.push(v);\n    }\n}\nout",
        ][style],
        &mp,
    );
    let hit = |e: i64| if op == "<" { e < k } else { e > k };
    let help_tests = (0..3)
        .map(|_| {
            let n = g.range(0, 30);
            eq(&helper, &[n.to_string()], &hit(n).to_string())
        })
        .collect();
    let main_tests = (0..3)
        .map(|_| {
            let l = g.nums(t, 0, 7);
            let out: Vec<i64> = l.iter().copied().filter(|&e| hit(e)).collect();
            eq(&main, &[lit(&l)], &vecl(&out, t))
        })
        .collect();
    vec![
        mk(
            "with_helper_filter",
            tpl("Returns true if $X is $W than $K.", &hp),
            &helper,
            format!("{x}: {t}"),
            "bool",
            tpl("$X $O $K", &hp),
            help_tests,
        ),
        mk(
            "with_helper_filter",
            tpl("Returns the numbers of $V that $H accepts.", &mp),
            &main,
            format!("{v}: &[{t}]"),
            &format!("Vec<{t}>"),
            body,
            main_tests,
        ),
    ]
}

macro_rules! family {
    ($name:literal, $group:literal, $held:expr, $make:ident) => {
        Family { name: $name, group: $group, held_out: $held, make: $make }
    };
}

/// Every family, in the order the reports list them. A family marked held-out is never in the
/// training files.
pub const FAMILIES: [Family; 49] = [
    family!("affine", "number", false, affine),
    family!("combine", "number", false, combine),
    family!("abs_diff", "number", false, abs_diff),
    family!("extreme3", "number", false, extreme3),
    family!("sign", "number", false, sign),
    family!("in_range", "number", true, in_range),
    family!("divisible", "number", false, divisible),
    family!("digit_sum", "number", true, digit_sum),
    family!("count_digits", "number", false, count_digits),
    family!("power", "number", false, power),
    family!("gcd", "number", false, gcd),
    family!("triangular", "number", false, triangular),
    family!("collatz", "number", false, collatz),
    family!("is_prime", "number", false, is_prime),
    family!("fizz_word", "number", false, fizz_word),
    family!("sat_sub", "number", false, sat_sub),
    family!("pair_ops", "number", false, pair_ops),
    family!("sum_slice", "slice", false, sum_slice),
    family!("count_where", "slice", false, count_where),
    family!("extreme_slice", "slice", false, extreme_slice),
    family!("contains", "slice", false, contains),
    family!("position_of", "slice", false, position_of),
    family!("map_each", "slice", false, map_each),
    family!("keep_if", "slice", false, keep_if),
    family!("dot", "slice", false, dot),
    family!("is_sorted", "slice", false, is_sorted),
    family!("prefix_sums", "slice", true, prefix_sums),
    family!("reversed", "slice", false, reversed),
    family!("first_and_last", "slice", true, first_and_last),
    family!("range_of", "slice", false, range_of),
    family!("average", "slice", false, average),
    family!("count_vowels", "text", false, count_vowels),
    family!("change_case", "text", false, change_case),
    family!("repeat_text", "text", false, repeat_text),
    family!("word_count", "text", false, word_count),
    family!("all_digits", "text", false, all_digits),
    family!("join_with", "text", true, join_with),
    family!("nth_char", "text", false, nth_char),
    family!("first_word", "text", false, first_word),
    family!("starts_upper", "text", false, starts_upper),
    family!("reverse_words", "text", false, reverse_words),
    family!("safe_div", "option", false, safe_div),
    family!("parse_or", "option", false, parse_or),
    family!("first_where", "option", false, first_where),
    family!("checked_add8", "option", false, checked_add8),
    family!("result_parse", "option", true, result_parse),
    family!("with_helper_count", "helper", false, with_helper_count),
    family!("with_helper_map", "helper", false, with_helper_map),
    family!("with_helper_filter", "helper", false, with_helper_filter),
];
