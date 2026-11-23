"""Five descriptive statistics, written by hand in pure Python.

There is not a single import in this file: no math, no statistics, no numpy,
not even "from x import y". Sorting, square root and flooring are all done
with code you can read line by line.

Everything uses plain Python lists, and no function changes the list it was
given. All input goes through one guard, check_values(), so the rules about
what counts as a number live in exactly one place.

The statistics are the sample ones (divide by n - 1), and the quantile is
type 7, which is the default in both R and NumPy.
"""

# Above this, float(n) is not n any more, so an int cannot survive the
# conversion. The bound is about the conversion, not about size.
MAX_SAFE = 2**53


def check_values(data):
    # The single input guard shared by every statistic in this file. It
    # returns a NEW list of the values, so the caller's list is never read
    # back or reordered, and every rejection names the position of the bad
    # item -- "index 3: ..." -- because "bad input" is not a finding anyone
    # can act on.
    #
    # What is refused, and why:
    #   bool                 True is an int in Python, but it is a flag, not
    #                        a measurement. Checked first, because every
    #                        isinstance(x, int) test below would accept it.
    #   str                  "3" is not a number just because it looks like
    #                        one. No coercion is attempted.
    #   bytes / bytearray    same reason as str.
    #   complex              has no ordering, so "the 25% quantile of it"
    #                        has no meaning.
    #   any other type       including Decimal and Fraction, which this v0.1
    #                        boundary does not accept.
    #   NaN                  a MISSING value. This file has no missing-value
    #                        policy, so it refuses rather than quietly
    #                        dropping rows. A drop-or-raise policy belongs in
    #                        stateskol's as_numeric(), not here.
    #   +inf / -inf          an infinite observation is a data error, not a
    #                        very large number.
    #   int above 2**53      a Python int of that size is exact, but every
    #                        statistic below converts it to a float, and a
    #                        float cannot hold it: 2**53 + 1 becomes 2**53.
    #                        Silent rounding is worse than a refusal. The
    #                        bound is about the conversion, not the size, so a
    #                        large FINITE float such as 3e100 is accepted --
    #                        no conversion happens, it is already a float.
    #
    # Without math.isnan and math.isinf, the two arithmetic facts used here
    # are: NaN is the only value that does not equal itself, and among
    # non-zero numbers only the infinities satisfy x + x == x. Note that
    # x + 1 == x is NOT usable, because it is also true for 1e308, which is
    # a perfectly legal finite measurement.
    values = list(data)
    for index, value in enumerate(values):
        if isinstance(value, bool):
            raise TypeError("index %d: bool is not a measurement: %r" % (index, value))
        if isinstance(value, str):
            raise TypeError("index %d: str is never coerced: %r" % (index, value))
        if isinstance(value, (bytes, bytearray)):
            raise TypeError("index %d: bytes is never coerced: %r" % (index, value))
        if isinstance(value, complex):
            raise TypeError("index %d: complex has no ordering: %r" % (index, value))
        if not isinstance(value, (int, float)):
            raise TypeError(
                "index %d: expected int or float, got %s: %r"
                % (index, type(value).__name__, value)
            )
        if isinstance(value, int) and abs(value) > MAX_SAFE:
            raise ValueError(
                "index %d: abs(n) > 2**53 would round silently as a float: %r"
                % (index, value)
            )
        if value != value:
            raise ValueError(
                "index %d: NaN is missing and no policy was given: %r" % (index, value)
            )
        if value != 0 and value + value == value:
            raise ValueError("index %d: infinite observation: %r" % (index, value))
    return values


def sort_copy(data):
    # Bubble sort on a copy of the data. Walk the list, swap any neighbour
    # pair that is the wrong way round, and repeat until a whole pass makes
    # no swap. It is O(n^2), which is fine here: we only sort samples a
    # person could check by hand, and it is easy to read.
    values = list(data)          # list() makes a copy, so the caller's list is untouched
    gap = len(values) - 1
    while gap > 0:
        swapped = False
        for index in range(gap):
            if values[index] > values[index + 1]:
                values[index], values[index + 1] = values[index + 1], values[index]
                swapped = True
        if not swapped:
            break                # a clean pass means the list is already ordered
        gap -= 1                 # the last 'gap' places are now in their final order
    return values


def sqrt(x):
    # Newton's method. If g guesses sqrt(x), then x/g guesses the other
    # factor, so their average (g + x/g)/2 is a better guess. Repeat until
    # two guesses in a row are closer than 1e-15.
    #
    # The stop rule is absolute, not relative, exactly as specified. That is
    # fine down to a root of about 1e-15 (an input near 1e-30); below that the
    # guesses halve toward the answer and the loop quits early, so
    # sqrt(1e-200) returns 8.881784197001252e-16 (2**-50) instead of 1e-100.
    # If you ever need a root that tiny, switch the test to
    # abs(better - guess) < 1e-15 * better, which keeps the same spirit but
    # scales with the answer.
    if x < 0:
        raise ValueError("sqrt is undefined for a negative number: %r" % (x,))
    if x == 0:
        return 0.0               # otherwise the very first x / g divides by zero
    guess = float(x)
    while True:
        better = (guess + x / guess) / 2.0
        if abs(better - guess) < 1e-15:
            return better
        guess = better


def quantile(data, p):
    # Type-7 quantile, the default in R (quantile(x, p, type = 7)) and in
    # NumPy (np.quantile(x, p)).
    #
    # Picture the sorted values laid out at positions 0, 1, 2, ... The
    # answer for probability p sits at the 0-indexed position
    #     h = (n - 1) * p
    # If h is a whole number, that value IS the answer. If it falls between
    # two values, we take a fraction of the way across the gap:
    #     lower + frac * (upper - lower)
    #
    # Edge cases handled: empty sample raises, n = 1 returns its only value,
    # p = 0 returns the minimum, p = 1 returns the maximum, and any p outside
    # [0, 1] raises.
    values = sort_copy(check_values(data))
    n = len(values)
    if n == 0:
        raise ValueError("quantile is undefined for an empty sample")
    if p < 0 or p > 1:
        raise ValueError("p must be between 0 and 1 inclusive, got %r" % (p,))
    if n == 1:
        return float(values[0])

    position = (n - 1) * p
    low = int(position)          # int() truncates toward 0, and position >= 0, so this floors
    frac = position - low
    if frac == 0.0:
        return float(values[low])

    upper = values[low + 1]
    gap = upper - values[low]
    return values[low] + frac * gap


def mean(data):
    # The arithmetic average: add everything up, divide by how many there are.
    values = check_values(data)
    n = len(values)
    if n == 0:
        raise ValueError("mean is undefined for an empty sample")
    total = 0.0
    for value in values:
        total += value
    return total / n


def variance(data):
    # SAMPLE variance, so the denominator is n - 1, not n. The n - 1 is
    # Bessel's correction: one degree of freedom is used up by estimating
    # the mean from the same data.
    #
    # Two-pass method, on purpose: first find the mean, then add up the
    # squared distance from that mean. The one-pass shortcut
    # (mean of squares minus square of the mean) subtracts two large, nearly
    # equal numbers and loses its digits to catastrophic cancellation.
    #
    # Edge cases: fewer than two values raises, because with one value there
    # is nothing to spread and dividing by n - 1 would divide by zero.
    values = check_values(data)
    n = len(values)
    if n < 2:
        raise ValueError("sample variance needs at least 2 values, got %d" % n)

    average = mean(values)
    squared_gaps = 0.0
    for value in values:
        gap = value - average
        squared_gaps += gap * gap
    return squared_gaps / (n - 1)


def stdev(data):
    # Sample standard deviation: just the square root of the sample
    # variance, which puts the spread back in the units of the data.
    return sqrt(variance(data))


def iqr(data):
    # Interquartile range = Q3 - Q1, with both quartiles taken as type-7
    # quantiles. This is deliberately NOT the Tukey hinge and NOT the
    # Moore-McCabe definition; those pick different positions and give
    # different answers on small samples.
    third_quartile = quantile(data, 0.75)
    first_quartile = quantile(data, 0.25)
    return third_quartile - first_quartile


def coefficient_variation(data):
    # CV = stdev / mean: the spread measured in units of the average, so two
    # samples on different scales can be compared. It is a ratio, not a
    # percentage; multiply by 100 to read it as a percent.
    #
    # Edge case: when the mean is 0 the ratio would divide by zero, and the
    # CV has no meaning there anyway, so we say so clearly.
    average = mean(data)
    if average == 0:
        raise ValueError(
            "coefficient of variation is undefined when the mean is 0"
        )
    return stdev(data) / average


if __name__ == "__main__":
    data = [4, 8, 15, 16, 23, 42]

    print("data:", data, " (n =", len(data), ")")
    print()
    print("min  (p=0.00) :", quantile(data, 0.00), "   # expected 4.0")
    print("Q1   (p=0.25) :", quantile(data, 0.25), "   # expected 9.75")
    print("Q2   (p=0.50) :", quantile(data, 0.50), "   # expected 15.5")
    print("Q3   (p=0.75) :", quantile(data, 0.75), "   # expected 21.25")
    print("max  (p=1.00) :", quantile(data, 1.00), "   # expected 42.0")
    print("IQR  (Q3-Q1)  :", iqr(data), "   # expected 11.5")
    print()
    print("mean          :", mean(data), "   # expected 18.0")
    print("variance      :", variance(data), "   # expected 182.0")
    print("stdev         :", stdev(data), "   # expected 13.490737563232042")
    print("CV   (s/mean) :", coefficient_variation(data), "   # expected 0.7494854201795579")
    print()

    # The input must survive untouched, so this prints the original order.
    print("input is unchanged:", data, "   # expected [4, 8, 15, 16, 23, 42]")

    # The refusals, so a reviewer can see exactly what each guard says.
    for label, call in (
        ("quantile([], 0.5)", lambda: quantile([], 0.5)),
        ("quantile(data, 1.5)", lambda: quantile(data, 1.5)),
        ("variance([7])", lambda: variance([7])),
        ("coefficient_variation([1, -1])", lambda: coefficient_variation([1, -1])),
        ("mean([4, True, 8])", lambda: mean([4, True, 8])),
        ("mean([4, '8', 8])", lambda: mean([4, "8", 8])),
        ("variance([4, 8, float('nan')])", lambda: variance([4, 8, float("nan")])),
        ("stdev([4, 8, float('inf')])", lambda: stdev([4, 8, float("inf")])),
        ("quantile([4, 8, None], 0.5)", lambda: quantile([4, 8, None], 0.5)),
        ("mean([0, 2**53 + 1])", lambda: mean([0, 2**53 + 1])),
    ):
        try:
            call()
            print("NO ERROR RAISED for", label, "<- that is a bug")
        except (TypeError, ValueError) as error:
            print("refused %-32s -> %s" % (label, error))

    # A finite float far above 2**53 is still a legal measurement. The guard
    # tests infinity with "x + x == x", which is false for 3e100, so this
    # passes. The true answer is 1e100; doubles can only carry
    # 9.999999999999998e+99, and np.std(ddof=1) returns exactly the same
    # digits, so the wobble is the format, not our arithmetic. (Note 2e308 is
    # NOT a large finite float: it overflows to inf the moment Python reads
    # the literal, and the guard refuses it -- NumPy would quietly hand back
    # nan instead.)
    print()
    print("finite but huge, accepted:", stdev([3e100, 1e100, 2e100]),
          "  # NumPy agrees: 9.999999999999998e+99, true answer 1e+100")

    # The bound is inclusive: 2**53 itself converts exactly, 2**53 + 1 does not.
    print("2**53 is accepted:        ", mean([2**53, 2**53]),
          "  # expected 9007199254740992.0, i.e. 2**53 exactly")

    # The one place this file is knowingly wrong, kept visible rather than
    # hidden: the sqrt stop rule is absolute, so it quits early on a root far
    # below 1e-15. This is the limit documented above sqrt(), not a bug.
    print("sqrt limit, see above:    ", sqrt(1e-200),
          "  # true answer 1e-100; 2**-50 is all the absolute rule allows")
