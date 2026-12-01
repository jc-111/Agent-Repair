"""Answer checking against BFCL ground truth (Python, single function only).

This is a trimmed port of BFCL's `simple_function_checker` and helpers from
gorilla/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py
(Apache License 2.0, Copyright the Gorilla/BFCL authors). Logic is copied unchanged except:
  * Java/JavaScript branches removed (we only use Python cases).
  * The OpenAI dot -> underscore name conversion is always applied.
  * Input is our call format {"name": ..., "arguments": {...}} instead of {name: args}.

Person 1 uses this to check that original calls pass and corrupted calls fail.
Person 2 can use it (or the real bfcl_eval package) as the success test.

Main entry point:
    check_call(call, bfcl_function, acceptable) -> {"valid": bool, "error": [...], "error_type": str}
"""

from __future__ import annotations

import re

from schema_tools import sanitize_name

PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


def standardize_string(input_string: str):
    regex_string = r"[ \,\.\/\-\_\*\^]"
    return re.sub(regex_string, "", input_string).lower().replace("'", '"')


def get_possible_answer_type(possible_answer: list):
    for answer in possible_answer:
        if answer != "":
            return type(answer)
    return None


def type_checker(param, value, possible_answer, expected_type_description,
                 expected_type_converted, nested_type_converted):
    result = {"valid": True, "error": [], "is_variable": False, "error_type": "type_error:simple"}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and possible_answer_type != expected_type_converted:
        is_variable = True

    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        for possible_answer_item in possible_answer:
            flag = True
            if type(possible_answer_item) == list:
                for value_item in value:
                    checker_result = type_checker(param, value_item, possible_answer_item,
                                                  str(nested_type_converted), nested_type_converted, None)
                    if not checker_result["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_variable}
        result["valid"] = False
        result["error"] = [f"Nested type checking failed for parameter {param!r}."]
        result["error_type"] = "type_error:nested"

    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and type(value) == possible_answer_type:
        result["is_variable"] = True
        return result

    result["valid"] = False
    result["error"].append(
        f"Incorrect type for parameter {param!r}. Expected type {expected_type_description}, "
        f"got {type(value).__name__}. Parameter value: {value!r}.")
    result["error_type"] = "type_error:simple"
    return result


def string_checker(param, model_output, possible_answer):
    std_possible = [standardize_string(a) for a in possible_answer if type(a) == str]
    if standardize_string(model_output) not in std_possible:
        return {"valid": False,
                "error": [f"Invalid value for parameter {param!r}: {model_output!r}. Expected one of {possible_answer}."],
                "error_type": "value_error:string"}
    return {"valid": True, "error": []}


def list_checker(param, model_output, possible_answer):
    std_output = [standardize_string(x) if type(x) == str else x for x in model_output]
    std_possible = []
    for answer in possible_answer:
        std_possible.append([standardize_string(x) if type(x) == str else x for x in answer])
    if std_output not in std_possible:
        return {"valid": False,
                "error": [f"Invalid value for parameter {param!r}: {model_output!r}. Expected one of {possible_answer}."],
                "error_type": "value_error:list/tuple"}
    return {"valid": True, "error": []}


def dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for possible_answer in possible_answers:
        if possible_answer == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        for key, value in model_output.items():
            if key not in possible_answer:
                result["error"].append(f"Unexpected dict key parameter: {key!r}.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
            std_value = standardize_string(value) if type(value) == str else value
            std_possible = [standardize_string(x) if type(x) == str else x for x in possible_answer[key]]
            if std_value not in std_possible:
                result["error"].append(f"Invalid value for parameter {key!r}: {value!r}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["error"].append(f"Missing dict key parameter: {key!r}.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for answer in possible_answers:
        flag = True
        if len(model_output) != len(answer):
            result = {"valid": False, "error": ["Wrong number of dictionaries in the list."],
                      "error_type": "value_error:list_dict_count"}
            continue
        for i in range(len(model_output)):
            result = dict_checker(param, model_output[i], [answer[i]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def check_call(call: dict, bfcl_function: dict, acceptable: dict) -> dict:
    """Check one call against BFCL ground truth.

    call:          {"name": "math_factorial", "arguments": {...}}  (sanitized name)
    bfcl_function: the ORIGINAL BFCL function definition (BFCL type names)
    acceptable:    BFCL ground truth, e.g. {"math.factorial": {"number": [5]}}
    """
    possible_answer = list(acceptable.values())[0]
    func_name = sanitize_name(bfcl_function["name"])
    param_details = bfcl_function["parameters"]["properties"]
    required_params = bfcl_function["parameters"]["required"]
    result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}

    if call.get("name") != func_name:
        return {"valid": False, "error": [f"Function name {func_name!r} not found in model output."],
                "error_type": "simple_function_checker:wrong_func_name"}

    model_params = call.get("arguments")
    if not isinstance(model_params, dict):
        return {"valid": False, "error": ["Arguments are not an object."],
                "error_type": "simple_function_checker:unparseable"}

    for param in required_params:
        if param not in model_params:
            return {"valid": False, "error": [f"Missing required parameter: {param!r}."],
                    "error_type": "simple_function_checker:missing_required"}

    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return {"valid": False, "error": [f"Unexpected parameter: {param!r}."],
                    "error_type": "simple_function_checker:unexpected_param"}

        expected_type_description = param_details[param]["type"]
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        nested_type_converted = None
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type = param_details[param]["items"]["type"]
            nested_type_converted = PYTHON_TYPE_MAPPING[nested_type]

        if expected_type_description == "tuple" and type(value) == tuple:
            value = list(value)
        if expected_type_description == "float" and type(value) == int:
            value = float(value)

        type_check_result = type_checker(param, value, possible_answer[param], expected_type_description,
                                         expected_type_converted, nested_type_converted)
        if not type_check_result["valid"]:
            return type_check_result
        is_variable = type_check_result["is_variable"]

        if not is_variable:
            if expected_type_converted == dict:
                sub = dict_checker(param, value, possible_answer[param])
                if not sub["valid"]:
                    return sub
                continue
            elif expected_type_converted == list and nested_type_converted == dict:
                sub = list_dict_checker(param, value, possible_answer[param])
                if not sub["valid"]:
                    return sub
                continue
            elif expected_type_converted == str:
                sub = string_checker(param, value, possible_answer[param])
                if not sub["valid"]:
                    return sub
                continue
            elif expected_type_converted == list:
                sub = list_checker(param, value, possible_answer[param])
                if not sub["valid"]:
                    return sub
                continue

        if value not in possible_answer[param]:
            return {"valid": False,
                    "error": [f"Invalid value for parameter {param!r}: {value!r}. Expected one of {possible_answer[param]}."],
                    "error_type": "value_error:others"}

    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return {"valid": False,
                    "error": [f"Optional parameter {param!r} not provided and not marked as optional."],
                    "error_type": "simple_function_checker:missing_optional"}

    return result
