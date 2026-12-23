"""Original Python exercises. Braces stand for a variable name, never user code."""

import random
from typing import NamedTuple

LISTS = "items numbers values scores prices grades results data nums points ages counts marks sizes costs weights distances samples totals amounts".split()
TEXT = "text name title word line message email username phrase query city address label sentence content value path filename color language".split()
NUM = "n x y number count size index total amount price age score value length limit speed width height level balance distance".split()
MAP = "record user config options settings profile person info mapping lookup row account product entry details payload params fields metadata response".split()

# Each line contains two requests with identical semantics and one target.
WRITE = [
    (
        LISTS,
        """
reverse {v}|reverse the list {v}|{v}[::-1]
sort {v}|sort {v} in ascending order|sorted({v})
sort {v} in descending order|sort {v} from largest to smallest|sorted({v}, reverse=True)
get the first item of {v}|get the first element in {v}|{v}[0]
get the last item of {v}|get the last element in {v}|{v}[-1]
get the second item of {v}|get the second element in {v}|{v}[1]
get the first three items of {v}|take the first 3 elements of {v}|{v}[:3]
get the last three items of {v}|take the last 3 elements of {v}|{v}[-3:]
skip the first item of {v}|remove the first element from {v} by slicing|{v}[1:]
skip the last item of {v}|remove the last element from {v} by slicing|{v}[:-1]
sum {v}|add up all numbers in {v}|sum({v})
find the maximum of {v}|get the largest number in {v}|max({v})
find the minimum of {v}|get the smallest number in {v}|min({v})
find the average of {v}|compute the mean of {v}|sum({v}) / len({v})
remove duplicates from {v}|deduplicate {v} preserving order|list(dict.fromkeys({v}))
count unique items in {v}|count distinct values in {v}|len(set({v}))
copy the list {v}|make a shallow copy of {v}|{v}.copy()
keep even numbers in {v}|filter {v} to even numbers|[i for i in {v} if i % 2 == 0]
keep odd numbers in {v}|filter {v} to odd numbers|[i for i in {v} if i % 2 != 0]
keep positive numbers in {v}|filter {v} to positive numbers|[i for i in {v} if i > 0]
square each number in {v}|square every element of {v}|[i ** 2 for i in {v}]
double each number in {v}|double every element of {v}|[i * 2 for i in {v}]
convert {v} to a tuple|turn {v} into a tuple|tuple({v})
convert {v} to a set|turn {v} into a set|set({v})
""",
    ),
    (
        TEXT,
        """
convert {v} to lowercase|lowercase {v}|{v}.lower()
convert {v} to uppercase|uppercase {v}|{v}.upper()
strip whitespace from {v}|trim {v}|{v}.strip()
split {v} into words|split {v} on whitespace|{v}.split()
split {v} by commas|split {v} on a comma|{v}.split(',')
count words in {v}|count the words in {v}|len({v}.split())
replace spaces with underscores in {v}|change spaces to underscores in {v}|{v}.replace(' ', '_')
check if {v} is a palindrome|test whether {v} is a palindrome|{v} == {v}[::-1]
check if {v} is all digits|test whether {v} contains only digits|{v}.isdigit()
reverse {v}|reverse the string {v}|{v}[::-1]
capitalize {v}|capitalize the first letter of {v}|{v}.capitalize()
convert {v} to an integer|parse {v} as an int|int({v})
""",
    ),
    (
        NUM,
        """
check if {v} is even|test whether {v} is even|{v} % 2 == 0
check if {v} is odd|test whether {v} is odd|{v} % 2 != 0
check if {v} is positive|test whether {v} is positive|{v} > 0
check if {v} is negative|test whether {v} is negative|{v} < 0
square {v}|compute the square of {v}|{v} ** 2
cube {v}|compute the cube of {v}|{v} ** 3
double {v}|multiply {v} by two|{v} * 2
find the absolute value of {v}|get the magnitude of {v}|abs({v})
round {v} to two decimal places|round {v} to 2 decimals|round({v}, 2)
convert {v} to a string|turn {v} into a string|str({v})
increment {v} by one|add 1 to {v} in place|{v} += 1
decrement {v} by one|subtract 1 from {v} in place|{v} -= 1
""",
    ),
    (
        MAP,
        """
list the keys of {v}|get all keys from {v} as a list|list({v}.keys())
list the values of {v}|get all values from {v} as a list|list({v}.values())
get name from {v} safely|look up name in {v} with a default of None|{v}.get('name')
check if {v} contains the key id|test whether id is a key in {v}|'id' in {v}
""",
    ),
    (
        LISTS + TEXT + MAP,
        """
get the length of {v}|find the length of {v}|len({v})
check if {v} is empty|test whether {v} is empty|not {v}
""",
    ),
]

# For each bug the request includes either an explicit goal or a broken snippet.
FIX = [
    (
        LISTS,
        """
get the last item|{v}[len({v})]|{v}[-1]  # Indexes start at zero
iterate over valid indexes|for i in range(len({v}) + 1):|for i in range(len({v})):  # Stop before the length
keep a sorted list|{v} = {v}.sort()|{v} = sorted({v})  # sort returns None
keep a reversed list|{v} = {v}.reverse()|{v} = {v}[::-1]  # reverse returns None
append one item|{v} = {v}.append(1)|{v}.append(1)  # append returns None
get the length|{v}.length|len({v})  # Use the len function
compute a safe average|sum({v}) / len({v})|sum({v}) / len({v}) if {v} else 0  # Guard against an empty list
avoid a shared default list|def add({v}=[]):|def add({v}=None):  # Create a fresh list inside when None
iterate over a list|for i in {v}|for i in {v}:  # Add the missing colon
""",
    ),
    (
        TEXT,
        """
convert to lowercase|{v}.lower|{v}.lower()  # Call the method
convert to uppercase|{v}.upper|{v}.upper()  # Call the method
strip whitespace|{v}.trim()|{v}.strip()  # Use strip in Python
check for None|if {v} == None:|if {v} is None:  # Use identity for None
compare strings|if {v} is 'ok':|if {v} == 'ok':  # Compare values
print in Python 3|print {v}|print({v})  # Call print as a function
""",
    ),
    (
        NUM,
        """
compare with zero|if {v} = 0:|if {v} == 0:  # Use equality for comparison
check if positive|if {v} > 0|if {v} > 0:  # Add the missing colon
square a number|{v} ^ 2|{v} ** 2  # Use exponentiation instead of XOR
increment by one|{v}++|{v} += 1  # Python has no increment operator
print a number with a label|print('value=' + {v})|print('value=' + str({v}))  # Convert the number to a string
check the range from 1 to 10|if {v} >= 1 or {v} <= 10:|if 1 <= {v} <= 10:  # Both bounds must hold
""",
    ),
    (
        MAP,
        """
avoid a missing key error|{v}['name']|{v}.get('name')  # Return None for a missing key
iterate over key value pairs|for k, v in {v}:|for k, v in {v}.items():  # Iterate over pairs
""",
    ),
]


class Example(NamedTuple):
    group: str
    prompt: str
    answer: str


def examples():
    train, test = [], []
    rng = random.Random(43)
    for group, tasks in [("write", WRITE), ("fix", FIX)]:
        for names, lines in tasks:
            for row in lines.strip().splitlines():
                first, second, answer = row.split("|")
                if group == "write":
                    variants = [
                        prefix + task
                        for task in (first, second)
                        for prefix in ("", "how do I ", "python: ", "write code to ")
                    ]
                else:
                    variants = [
                        prefix + second for prefix in ("fix: ", "debug ", "fix this code: ", "fix ")
                    ]
                    variants += [
                        prefix + first + ": " + second for prefix in ("fix to ", "debug to ")
                    ]
                held = rng.sample(names, 3)
                for name in names:
                    prompts = [rng.choice(variants)] if name in held else variants
                    for prompt in prompts:
                        target = test if name in held else train
                        target.append(Example(group, prompt.format(v=name), answer.format(v=name)))
    return train, test
