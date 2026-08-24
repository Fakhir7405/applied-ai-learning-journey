SENSITIVE_ACTIONS = [
    "delete",
    "send_email",
    "purchase",
    "modify_production",
]


def check_permission(
    agent_role,
    action
):

    if agent_role == "researcher":

        if action in SENSITIVE_ACTIONS:

            return {
                "allowed": False,
                "reason": (
                    "Researcher does not "
                    "have permission for "
                    f"'{action}'."
                )
            }


    if agent_role == "reviewer":

        if action in SENSITIVE_ACTIONS:

            return {
                "allowed": False,
                "reason": (
                    "Reviewer does not "
                    "have permission for "
                    f"'{action}'."
                )
            }


    return {
        "allowed": True,
        "reason": "Permission granted."
    }


def validate_output(
    output
):

    if not output:

        return {
            "valid": False,
            "reason": "Empty output."
        }


    if len(output.strip()) < 20:

        return {
            "valid": False,
            "reason": (
                "Output is too short."
            )
        }


    return {
        "valid": True,
        "reason": "Output passed validation."
    }