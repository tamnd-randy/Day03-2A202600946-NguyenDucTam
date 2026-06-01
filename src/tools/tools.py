"""
E-commerce tools for the ReAct Agent.
Scenario: "The Smart E-commerce Assistant"
Tools: check_stock, get_discount, calc_shipping, calculator
"""

import json
import re
from typing import Any


# ============================================================
# Tool Functions
# ============================================================

def check_stock(item_name: str) -> str:
    """
    Check the stock availability and price for a given item.
    Args:
        item_name: The name of the product to look up (e.g., "iPhone", "MacBook").
    Returns:
        JSON string with item name, available quantity, and unit price.
    """
    # Simulated product database
    inventory = {
        "iphone": {"item": "iPhone 15", "quantity": 50, "price": 999.0},
        "iphone 15": {"item": "iPhone 15", "quantity": 50, "price": 999.0},
        "iphone 16": {"item": "iPhone 16", "quantity": 30, "price": 1199.0},
        "macbook": {"item": "MacBook Pro M3", "quantity": 20, "price": 2499.0},
        "macbook pro": {"item": "MacBook Pro M3", "quantity": 20, "price": 2499.0},
        "airpods": {"item": "AirPods Pro 2", "quantity": 100, "price": 249.0},
        "airpods pro": {"item": "AirPods Pro 2", "quantity": 100, "price": 249.0},
        "ipad": {"item": "iPad Air M2", "quantity": 35, "price": 799.0},
        "ipad air": {"item": "iPad Air M2", "quantity": 35, "price": 799.0},
        "apple watch": {"item": "Apple Watch Series 9", "quantity": 60, "price": 399.0},
        "samsung galaxy": {"item": "Samsung Galaxy S24", "quantity": 40, "price": 899.0},
    }

    key = item_name.strip().lower()
    if key in inventory:
        return json.dumps(inventory[key])
    else:
        return json.dumps({"error": f"Item '{item_name}' not found in inventory."})


def get_discount(coupon_code: str) -> str:
    """
    Look up a coupon code and return the discount percentage.
    Args:
        coupon_code: The coupon code string (e.g., "WINNER", "SAVE10").
    Returns:
        JSON string with coupon code, discount percentage, and validity.
    """
    # Simulated coupon database
    coupons = {
        "WINNER": {"code": "WINNER", "discount_percent": 15, "valid": True},
        "SAVE10": {"code": "SAVE10", "discount_percent": 10, "valid": True},
        "SUMMER25": {"code": "SUMMER25", "discount_percent": 25, "valid": True},
        "EXPIRED50": {"code": "EXPIRED50", "discount_percent": 50, "valid": False},
        "WELCOME5": {"code": "WELCOME5", "discount_percent": 5, "valid": True},
        "VIP20": {"code": "VIP20", "discount_percent": 20, "valid": True},
    }

    key = coupon_code.strip().upper()
    if key in coupons:
        return json.dumps(coupons[key])
    else:
        return json.dumps({"code": coupon_code, "discount_percent": 0, "valid": False, "error": "Coupon not found."})


def calc_shipping(weight_kg: float, destination: str) -> str:
    """
    Calculate shipping cost based on package weight and destination city.
    Args:
        weight_kg: Total weight in kilograms (float).
        destination: Destination city name (e.g., "Hanoi", "Ho Chi Minh City", "Da Nang").
    Returns:
        JSON string with destination, weight, and shipping cost in USD.
    """
    # Simulated shipping rates (base + per kg)
    shipping_rates = {
        "hanoi": {"base": 5.0, "per_kg": 1.5},
        "ho chi minh city": {"base": 5.0, "per_kg": 1.5},
        "hcm": {"base": 5.0, "per_kg": 1.5},
        "da nang": {"base": 6.0, "per_kg": 2.0},
        "hai phong": {"base": 7.0, "per_kg": 2.5},
        "new york": {"base": 25.0, "per_kg": 5.0},
        "tokyo": {"base": 20.0, "per_kg": 4.0},
        "london": {"base": 30.0, "per_kg": 6.0},
        "singapore": {"base": 15.0, "per_kg": 3.0},
    }

    try:
        weight = float(weight_kg)
    except (ValueError, TypeError):
        return json.dumps({"error": f"Invalid weight: '{weight_kg}'. Must be a number."})

    dest_key = destination.strip().lower()
    if dest_key in shipping_rates:
        rate = shipping_rates[dest_key]
        cost = rate["base"] + rate["per_kg"] * weight
        return json.dumps({
            "destination": destination,
            "weight_kg": weight,
            "shipping_cost": round(cost, 2)
        })
    else:
        # Default rate for unknown destinations
        cost = 10.0 + 3.0 * weight
        return json.dumps({
            "destination": destination,
            "weight_kg": weight,
            "shipping_cost": round(cost, 2),
            "note": "Default international shipping rate applied."
        })


def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Args:
        expression: A math expression string (e.g., "2 * 999 * 0.85 + 12.5").
    Returns:
        The result of the calculation as a string.
    """
    try:
        # Sanitize: only allow numbers, operators, parentheses, dots, spaces
        sanitized = expression.strip()
        if not re.match(r'^[\d\s\+\-\*/\(\)\.\%]+$', sanitized):
            return json.dumps({"error": f"Invalid expression: '{expression}'. Only numbers and basic operators (+, -, *, /, %, parentheses) are allowed."})
        
        result = eval(sanitized)  # Safe because we sanitized the input
        return str(round(result, 2)) if isinstance(result, float) else str(result)
    except Exception as e:
        return json.dumps({"error": f"Calculation error: {str(e)}"})


# ============================================================
# Tool Registry — used by the Agent
# ============================================================

TOOL_REGISTRY = [
    {
        "name": "check_stock",
        "description": "Check stock availability and unit price for a product. Input: item_name (string, e.g. 'iPhone', 'MacBook'). Returns JSON with item name, quantity available, and unit price in USD.",
        "function": check_stock
    },
    {
        "name": "get_discount",
        "description": "Look up a coupon/discount code. Input: coupon_code (string, e.g. 'WINNER', 'SAVE10'). Returns JSON with code, discount_percent, and whether it is valid.",
        "function": get_discount
    },
    {
        "name": "calc_shipping",
        "description": "Calculate shipping cost for a package. Input: weight_kg (float, total weight in kg), destination (string, city name e.g. 'Hanoi'). Returns JSON with destination, weight, and shipping_cost in USD.",
        "function": calc_shipping
    },
    {
        "name": "calculator",
        "description": "Evaluate a mathematical expression. Input: expression (string, e.g. '2 * 999 * 0.85 + 12.5'). Returns the numerical result. Use this for any arithmetic calculations.",
        "function": calculator
    },
]
