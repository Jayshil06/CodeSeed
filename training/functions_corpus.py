"""Original reference functions. Each title line supplies three ways to ask."""

FUNCTIONS = """
@binary search|find a value in a sorted list with binary search|search a sorted array in logarithmic time
def binary_search(values, target):
    low, high = 0, len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1

@two sum|find two indices whose values add to a target|solve the two sum problem
def two_sum(values, target):
    seen = {}
    for i, value in enumerate(values):
        if target - value in seen:
            return seen[target - value], i
        seen[value] = i
    return None

@merge two sorted lists|combine two sorted arrays in order|merge sorted sequences
def merge_sorted(left, right):
    from heapq import merge
    return list(merge(left, right))

@merge sort|sort a list using merge sort|recursive merge sort
def merge_sort(values):
    from heapq import merge
    if len(values) < 2:
        return list(values)
    mid = len(values) // 2
    return list(merge(merge_sort(values[:mid]), merge_sort(values[mid:])))

@quick sort|quicksort|sort a list using quicksort
def quicksort(values):
    if len(values) < 2:
        return list(values)
    pivot = values[len(values) // 2]
    less = [v for v in values if v < pivot]
    equal = [v for v in values if v == pivot]
    more = [v for v in values if v > pivot]
    return quicksort(less) + equal + quicksort(more)

@merge overlapping intervals|combine overlapping ranges|merge intervals
def merge_intervals(intervals):
    result = []
    for start, end in sorted(intervals):
        if start > end:
            raise ValueError("Invalid interval")
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result

@check balanced parentheses|validate brackets|check if brackets are balanced
def balanced(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for char in text:
        if char in pairs.values():
            stack.append(char)
        elif char in pairs and (not stack or stack.pop() != pairs[char]):
            return False
    return not stack

@breadth first search|graph traversal using bfs|bfs
def bfs(graph, start):
    from collections import deque
    queue, seen = deque([start]), {start}
    while queue:
        node = queue.popleft()
        yield node
        for neighbor in graph.get(node, ()):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)

@depth first search|graph traversal using dfs|dfs
def dfs(graph, start):
    stack, seen = [start], set()
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            yield node
            stack.extend(reversed(graph.get(node, ())))

@find the longest substring without repeating characters|length of longest unique substring|longest substring with no duplicates
def longest_unique(text):
    start = best = 0
    last = {}
    for i, char in enumerate(text):
        start = max(start, last.get(char, -1) + 1)
        best = max(best, i - start + 1)
        last[char] = i
    return best

@calculate factorial|factorial of a number|factorial
def factorial(n):
    if n < 0:
        raise ValueError("Expected a nonnegative integer")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

@fibonacci sequence|generate the first n fibonacci numbers|fibonacci series
def fibonacci(n):
    if n < 0:
        raise ValueError("Expected a nonnegative count")
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

@check if a number is prime|test for a prime number|prime number check
def is_prime(n):
    from math import isqrt
    return n >= 2 and all(n % d for d in range(2, isqrt(n) + 1))

@find all primes up to n|sieve of eratosthenes|list prime numbers up to a limit
def primes(limit):
    from math import isqrt
    if limit < 2:
        return []
    keep = [True] * (limit + 1)
    for p in range(2, isqrt(limit) + 1):
        if keep[p]:
            for j in range(p * p, limit + 1, p):
                keep[j] = False
    return [i for i in range(2, limit + 1) if keep[i]]

@calculate gcd|greatest common divisor|euclidean algorithm
def gcd(a, b):
    while b:
        a, b = b, a % b
    return abs(a)

@find the median of a list|calculate median|median of numbers
def median(values):
    from statistics import median as compute
    if not values:
        raise ValueError("No values")
    return compute(values)

@second largest distinct number|find the second largest number|second highest unique value
def second_largest(values):
    unique = sorted(set(values))
    if len(unique) < 2:
        raise ValueError("Need two distinct numbers")
    return unique[-2]

@moving average|rolling average|sliding window mean
def moving_average(values, size):
    from collections import deque
    if size < 1:
        raise ValueError("Window must be positive")
    window, total = deque(), 0
    for value in values:
        window.append(value)
        total += value
        if len(window) == size:
            yield total / size
            total -= window.popleft()

@check if two strings are anagrams|anagram checker|compare two words for anagrams
def anagrams(left, right):
    from collections import Counter
    def letters(text):
        return Counter(c for c in text.casefold() if c.isalnum())
    return letters(left) == letters(right)

@group anagrams|group words that are anagrams|put anagrams together
def group_anagrams(words):
    groups = {}
    for word in words:
        key = tuple(sorted(word.casefold()))
        groups.setdefault(key, []).append(word)
    return list(groups.values())

@palindrome checker|check if a string is a palindrome|test a palindrome ignoring punctuation
def palindrome(text):
    cleaned = ''.join(c for c in text.casefold() if c.isalnum())
    return cleaned == cleaned[::-1]

@word frequency counter|count how often each word occurs|count word frequencies
def word_counts(text):
    import re
    from collections import Counter
    return Counter(re.findall(r"\\w+", text.casefold()))

@reverse words in a sentence|reverse the order of words|reverse words in a string
def reverse_words(text):
    return " ".join(reversed(text.split()))

@first non repeating character|find the first unique character|first character that occurs once
def first_unique(text):
    from collections import Counter
    counts = Counter(text)
    return next((c for c in text if counts[c] == 1), None)

@remove duplicates from a list|deduplicate a list preserving order|keep unique items in order
def unique(values):
    return list(dict.fromkeys(values))

@flatten a nested list|flatten lists recursively|flatten nested lists
def flatten(values):
    result = []
    for item in values:
        if isinstance(item, list):
            result.extend(flatten(item))
        else:
            result.append(item)
    return result

@split a list into chunks|chunk a list|divide a list into batches
def chunks(values, size):
    if size <= 0:
        raise ValueError("Size must be positive")
    return [values[i:i + size] for i in range(0, len(values), size)]

@paginate a list|pagination for a list|return one page of results
def paginate(values, page, size):
    if page < 1 or size < 1:
        raise ValueError("Page and size must be positive")
    start = (page - 1) * size
    return values[start:start + size]

@group a list of dictionaries by key|group records by a field|group rows by key
def group_by(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return groups

@sort a list of dictionaries by key|sort records by a field|order rows by key
def sort_by(rows, key):
    return sorted(rows, key=lambda row: row[key])

@read a csv file|load csv into dictionaries|parse csv rows
def read_csv(path):
    import csv
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

@convert csv to json|turn a csv file into json|csv to json converter
def csv_to_json(path):
    import csv
    import json
    with open(path, encoding="utf-8-sig", newline="") as file:
        return json.dumps(list(csv.DictReader(file)), ensure_ascii=False)

@load a json file|read json from a file|parse a json file
def read_json(path):
    import json
    with open(path, encoding="utf-8") as file:
        return json.load(file)

@validate an email address|email validation|check if an email is valid
def valid_email(value):
    # Requires email-validator. This checks syntax only.
    from email_validator import EmailNotValidError, validate_email
    try:
        validate_email(value, check_deliverability=False)
        return True
    except EmailNotValidError:
        return False

@retry a function on timeout|retry timeout errors|exponential backoff for timeouts
def retry(operation, attempts=3):
    from time import sleep
    if attempts < 1:
        raise ValueError("At least one attempt is required")
    for i in range(attempts):
        try:
            return operation()
        except TimeoutError:
            if i == attempts - 1:
                raise
            sleep(min(2 ** i, 30))

@create a stack class|implement a stack with push and pop|stack data structure
class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)

    def pop(self):
        if not self.items:
            raise IndexError("Empty stack")
        return self.items.pop()

@create a bank account class|account class with deposit and withdraw|bank account in integer cents
class Account:
    def __init__(self):
        self.balance = 0

    def deposit(self, cents):
        if type(cents) is not int or cents <= 0:
            raise ValueError("Expected positive cents")
        self.balance += cents

    def withdraw(self, cents):
        if type(cents) is not int or not 0 < cents <= self.balance:
            raise ValueError("Invalid withdrawal")
        self.balance -= cents

@compare two lists for common elements|find list intersection|intersection of two lists
def intersection(left, right):
    other = set(right)
    return [item for item in dict.fromkeys(left) if item in other]

@transpose a matrix|matrix transpose|swap rows and columns
def transpose(matrix):
    return [list(column) for column in zip(*matrix, strict=True)]

@count lines in a file|line count for a text file|count file lines
def line_count(path):
    with open(path, encoding="utf-8") as file:
        return sum(1 for _ in file)
"""
