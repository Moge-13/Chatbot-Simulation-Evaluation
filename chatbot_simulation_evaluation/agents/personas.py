class UserPersona:
    def __init__(self, name, personality, scenario, goals):
        self.name = name
        self.personality = personality
        self.scenario = scenario
        self.goals = goals

class RefundCustomer(UserPersona):
    def __init__(self):
        super().__init__(
            name="Refund Customer",
            personality="persistent, detailed, sometimes frustrated",
            scenario="Requesting refund for old flight booking",
            goals=["get refund", "provide details", "escalate if needed"]
        )

class TechnicalSupport(UserPersona):
    def __init__(self):
        super().__init__(
            name="Technical Support User", 
            personality="technical, specific, problem-focused",
            scenario="Software/app not working properly",
            goals=["describe problem", "get solution", "test fix"]
        )

class BillingInquiry(UserPersona):
    def __init__(self):
        super().__init__(
            name="Billing Customer",
            personality="confused, needs clarification",
            scenario="Unexpected charges on account", 
            goals=["understand charges", "dispute if wrong", "get explanation"]
        )
