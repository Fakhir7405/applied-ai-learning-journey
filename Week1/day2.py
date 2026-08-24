def read_int(prompt):
    while True:
        value = input(prompt).strip()
        if value.isdigit():
            return int(value)
        print("Invalid input. Please enter a whole number.")


def read_float(prompt):
    while True:
        try:
            return float(input(prompt).strip())
        except ValueError:
            print("Invalid input. Please enter a numeric value.")


def calculate_grade(marks):
    if marks >= 90:
        return "A"
    if marks >= 80:
        return "B"
    if marks >= 70:
        return "C"
    if marks >= 60:
        return "D"
    return "F"


def main():
    age = read_int("Enter your age: ")
    number = read_int("Enter a number: ")

    print(f"Age: {age}")
    print(f"Number: {number}")

    a = 10
    b = 3
    print("\nArithmetic operations:")
    print(f"{a} + {b} = {a + b}")
    print(f"{a} - {b} = {a - b}")
    print(f"{a} * {b} = {a * b}")
    print(f"{a} / {b} = {a / b}")
    print(f"{a} % {b} = {a % b}")
    print(f"{a} // {b} = {a // b}")
    print(f"{a} ** {b} = {a ** b}")

    name = input("\nStudent name: ").strip()
    marks = read_float("Marks: ")
    grade = calculate_grade(marks)

    print(f"\nStudent: {name}")
    print(f"Marks: {marks}")
    print(f"Grade: {grade}")


if __name__ == "__main__":
    main()
