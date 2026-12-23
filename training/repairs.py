"""Error descriptions, broken inputs and corrected code with explanations."""

REPAIRS = """
@IndexError list index out of range in a loop|fix off by one error in list iteration|loop goes past the last index
for i in range(len(items) + 1):
    print(items[i])
---
# Iterate directly to avoid indexing past the end.
for item in items:
    print(item)

@IndexError on an empty list|get last element safely when list is empty|list index out of range on last item
def last(items):
    return items[-1]
---
def last(items):
    # An empty list has no last element.
    return items[-1] if items else None

@mutable default argument|list keeps old values between calls|shared list default parameter
def add(item, items=[]):
    items.append(item)
    return items
---
def add(item, items=None):
    # Default arguments are evaluated only once.
    if items is None:
        items = []
    items.append(item)
    return items

@ZeroDivisionError division by zero|handle divide by zero|safe division
def divide(a, b):
    return a / b
---
def divide(a, b):
    # Return None for an undefined quotient.
    return a / b if b != 0 else None

@ZeroDivisionError on empty average|mean fails on an empty list|division by zero calculating average
def average(nums):
    return sum(nums) / len(nums)
---
def average(nums):
    # An empty sequence has no arithmetic mean.
    return sum(nums) / len(nums) if nums else None

@KeyError missing name|missing dictionary key name|avoid keyerror when reading name
def get_name(user):
    return user["name"]
---
def get_name(user):
    # Use a fallback when the key is absent.
    return user.get("name", "Unknown")

@TypeError can only concatenate str and int|cannot concatenate string and integer|print age with a string
def show(age):
    print("Age: " + age)
---
def show(age):
    # Formatting converts the number to text.
    print(f"Age: {age}")

@ValueError invalid literal for int|convert invalid input to integer safely|int fails for a bad string
def parse(text):
    return int(text)
---
def parse(text):
    # Treat invalid or missing values as absent.
    try:
        return int(text)
    except (ValueError, TypeError):
        return None

@AttributeError NoneType has no attribute strip|strip fails on None|strip optional string
def clean(text):
    return text.strip()
---
def clean(text):
    # Only call strip on a string.
    return text.strip() if text is not None else ""

@remove items while iterating|skipped elements when removing from list|list changes during iteration
for item in items:
    if item < 0:
        items.remove(item)
---
# Build the filtered list first, then update the original in place.
items[:] = [item for item in items if item >= 0]

@dictionary changed size during iteration|delete keys while looping over dict|RuntimeError dictionary changed size
for key in data:
    if data[key] is None:
        del data[key]
---
# Iterate over a snapshot of the keys.
for key in list(data):
    if data[key] is None:
        del data[key]

@sort returns None|sorted list becomes None|why is list sort returning None
def ordered(items):
    return items.sort()
---
def ordered(items):
    # sort mutates its input and returns None.
    return sorted(items)

@recursion error in factorial|maximum recursion depth exceeded in factorial|missing base case factorial
def factorial(n):
    return n * factorial(n - 1)
---
def factorial(n):
    # Avoid unbounded recursion and reject negatives.
    if n < 0:
        raise ValueError("Expected a nonnegative integer")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

@infinite loop in binary search|binary search stuck|binary search bounds not shrinking
if values[mid] < target:
    low = mid
else:
    high = mid
---
def binary_search(values, target):
    low, high = 0, len(values) - 1
    while low <= high:
        mid = (low + high) // 2
        if values[mid] == target:
            return mid
        # Exclude the midpoint so each step shrinks the interval.
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1

@async coroutine was never awaited|forgot to await coroutine|runtime warning unawaited coroutine
async def load():
    return fetch()
---
async def load():
    # Await the coroutine to return its result.
    return await fetch()

@late binding lambda in loop|all lambdas return the same value|closure captures last loop variable
callbacks = [lambda: i for i in range(5)]
---
# Bind each value when its lambda is created.
callbacks = [lambda i=i: i for i in range(5)]

@matrix rows change together|nested list shared references|all rows updated when changing one
matrix = [[0] * cols] * rows
---
# Allocate an independent list for each row.
matrix = [[0] * cols for _ in range(rows)]

@JSONDecodeError invalid json|handle bad json string|json loads fails on invalid input
def parse_json(text):
    return json.loads(text)
---
def parse_json(text):
    import json
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON at line {error.lineno}") from error

@FileNotFoundError reading a file|handle missing text file|file not found error when reading
def read_text(path):
    return open(path).read()
---
def read_text(path):
    # Close the file and return None only when it is missing.
    try:
        with open(path, encoding="utf-8") as file:
            return file.read()
    except FileNotFoundError:
        return None

@UnboundLocalError local variable referenced before assignment|counter used before assignment|function cannot increment count
def increment():
    count += 1
    return count
---
def increment(count):
    # Pass the current count in and use the returned value.
    return count + 1

@TypeError list object is not callable|list treated like a function|used parentheses for list indexing
def first(items):
    return items(0)
---
def first(items):
    # Use brackets for indexing and guard the empty case.
    return items[0] if items else None

@sqlite incorrect number of bindings|sqlite single parameter tuple|binding error in sqlite query
cursor.execute("SELECT * FROM users WHERE id=?", (user_id))
---
# A one-element tuple needs a trailing comma.
cursor.execute("SELECT * FROM users WHERE id=?", (user_id,))

@fastapi 422 missing request body|fastapi post reads query instead of json|receive json body in fastapi
@app.post("/users")
def create(name: str):
    return name
---
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI()

class UserInput(BaseModel):
    name: str = Field(min_length=1)

@app.post("/users")
def create(user: UserInput):
    # Send a JSON object with a name field.
    return user

@fastapi returns 200 instead of 404|missing user should return not found|raise HTTPException for a missing user
if user is None:
    return {"error": "not found"}
---
from fastapi import HTTPException

# Raise the exception to set the HTTP response status.
if user is None:
    raise HTTPException(status_code=404, detail="User not found")
"""
