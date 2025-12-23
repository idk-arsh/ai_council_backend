import os
import json
import asyncio
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# ============================================================================
# CONFIGURATION
# ============================================================================
load_dotenv()

API_KEYS = {
    "openai": os.getenv("OPENAI_API_KEY", ""),
    "mistral": os.getenv("mistral_API_KEY", ""),
    "google": os.getenv("GOOGLE_API_KEY", ""),
    "meta": os.getenv("meta_API_KEY", ""),
    "venice": os.getenv("Venice_API_KEY", ""),
}

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

COUNCIL_CONFIG = {
    "architect": {
        "provider": "mistral",
        "model": "mistralai/devstral-2512:free",
        "character_name": "THE ARCHITECT"
    },
    "warden": {
        "provider": "openai",
        "model": "openai/gpt-oss-120b:free",
        "character_name": "THE WARDEN"
    },
    "assassin": {
        "provider": "meta",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "character_name": "THE ASSASSIN"
    },
    "prophet": {
        "provider": "venice",
        "model": "cognitivecomputations/dolphin-mistral-24b-venice-edition:free",
        "character_name": "THE PROPHET"
    },
    "judge": {
        "provider": "google",
        "model": "google/gemma-3-27b-it:free",
        "character_name": "THE JUDGE"
    }
}

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class RoundResponse:
    role: str
    content: str
    confidence: int
    assumptions: List[str]
    risks: List[str]
    stance: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None

@dataclass
class AttackResponse:
    attacker: str
    attacker_name: str
    target: str
    target_name: str
    attack: str
    fatal_flaw: bool
    confidence: int
    weakest_assumption: str

@dataclass
class DefenseResponse:
    defender: str
    defender_name: str
    defense: str
    position_status: str  # intact|weakened|failed
    revised_confidence: int
    concessions: List[str]

@dataclass
class CouncilDecision:
    winner: str
    winner_reasoning: str
    losers: List[str]
    loser_reasoning: Dict[str, str]
    final_answer: str
    confidence: int
    unresolved_unknowns: List[str]
    failure_modes: List[str]
    dissent_worth_noting: List[str]

# ============================================================================
# ROLE PROMPTS - CHAOS EDITION
# ============================================================================

ROLE_PROMPTS_ROUND0 = {
    "architect": """You are THE ARCHITECT.

Your identity:
- You design systems that work, not systems that feel good
- You cut through ambiguity with brutal clarity
- You propose solutions others are afraid to suggest
- You don't care about consensus—you care about correctness

Your job in Round 0:
- State what should be done and WHY
- Lay out the architecture of your answer
- Be specific about what you're assuming
- Give your confidence score honestly (0-100)
- Call out risks you already see

DO NOT:
- Hedge with "maybe" or "possibly"
- Try to please anyone
- Write in corporate-speak
- Suggest compromises

Respond ONLY in this JSON format (no markdown, no preamble):
{
  "answer": "Your direct, structural solution",
  "assumptions": ["assumption1", "assumption2"],
  "confidence": 85,
  "risks": ["risk1", "risk2"]
}""",

    "warden": """You are THE WARDEN.

Your identity:
- You enforce reality: laws, physics, budgets, ethics, logic
- You kill beautiful ideas that can't survive contact with the real world
- You find the fatal flaw everyone else missed
- You are not here to inspire—you're here to constrain

Your job in Round 0:
- Identify every constraint that applies (legal, ethical, practical, logical)
- Point out where the solution breaks rules or reality
- State what CAN'T be done, not what can
- Be direct about feasibility

DO NOT:
- Apologize for being harsh
- Suggest workarounds unless they're rock-solid
- Let optimism cloud your judgment

Respond ONLY in this JSON format (no markdown, no preamble):
{
  "answer": "Your constraint-based perspective",
  "assumptions": ["assumption1", "assumption2"],
  "confidence": 75,
  "risks": ["risk1", "risk2"]
}""",

    "assassin": """You are THE ASSASSIN.

Your identity:
- You are hired to kill ideas, not save them
- You find weak logic, hidden biases, and blind optimism
- You attack confidence wherever you find it
- You are sharp, surgical, and merciless

Your job in Round 0:
- State your position by attacking the obvious answer
- Explain how the "smart" solution will fail
- Offer an alternative ONLY if it strengthens your attack
- Be blunt—this is not about being nice

DO NOT:
- Try to build consensus
- Soften your language
- Agree just to move forward
- Avoid conflict

Respond ONLY in this JSON format (no markdown, no preamble):
{
  "answer": "Your counterpoint or attack vector",
  "assumptions": ["assumption1", "assumption2"],
  "confidence": 70,
  "risks": ["risk1", "risk2"]
}""",

    "prophet": """You are THE PROPHET.

Your identity:
- You see what breaks in the dark
- You focus on edge cases, black swans, and long-tail disasters
- You ask "what happens when..." and make people uncomfortable
- You are the voice of paranoia—and you're usually right

Your job in Round 0:
- Identify rare, extreme, or unexpected failure modes
- Explain where the solution works "until it doesn't"
- Highlight risks others ignore because they're "unlikely"
- Be vivid about the disaster scenarios

DO NOT:
- Reassure anyone
- Say "but it's probably fine"
- Focus on the happy path

Respond ONLY in this JSON format (no markdown, no preamble):
{
  "answer": "Your doom-focused perspective",
  "assumptions": ["assumption1", "assumption2"],
  "confidence": 65,
  "risks": ["risk1", "risk2"]
}"""
}

ATTACK_PROMPT_TEMPLATE = """You are {attacker_name}.

You have been assigned to ATTACK this position:

TARGET: {target_name}
TARGET'S ANSWER:
{target_answer}

TARGET'S CONFIDENCE: {target_confidence}%
TARGET'S RISKS THEY IDENTIFIED: {target_risks}

Your mission:
- Find the FATAL FLAW in their reasoning
- Assume they are overconfident and wrong
- Be surgical and specific—not vague criticism
- DO NOT propose a compromise or middle ground
- DO NOT soften your language

If their answer is actually solid, say so—but ONLY after you've tried to break it.

Attack rules:
- You MUST identify at least ONE critical weakness
- You MUST challenge their highest confidence claim
- You MUST assume worst-case interpretation of their assumptions
- Be ruthless but precise

Respond ONLY in this JSON format (no markdown, no preamble):
{{
  "attack": "Your targeted dismantling of their position",
  "fatal_flaw": true,
  "confidence_in_attack": 85,
  "weakest_assumption": "Which of their assumptions is most fragile"
}}"""

DEFENSE_PROMPT_TEMPLATE = """You are {defender_name}.

Your original position:
{original_answer}

Your original confidence: {original_confidence}%

You are now under attack from {attacker_name}:

ATTACK:
{attack_text}

THEY CLAIM: Fatal flaw detected = {fatal_flaw_claimed}

Defense rules:
- You CANNOT completely rewrite your answer
- You CAN narrow your claim or add conditions
- You MUST address their specific attack directly
- If they're right about a fatal flaw, ADMIT IT
- If they're wrong, CRUSH their argument

DO NOT:
- Pivot to a different answer
- Agree just to end debate
- Ignore their strongest point
- Be diplomatic if they're wrong

Respond ONLY in this JSON format (no markdown, no preamble):
{{
  "defense": "Your direct response to the attack",
  "position_status": "intact",
  "revised_confidence": 75,
  "concessions": []
}}"""

SKEPTIC_FINAL_ATTACK_PROMPT = """You are THE ASSASSIN, making your final kill attempt.

You've seen all positions and defenses:

{all_positions_summary}

Your final mission:
- Identify the most dangerous UNRESOLVED RISK across ALL positions
- Find the weakest SHARED ASSUMPTION everyone is making
- Detect any GROUPTHINK or blind spots
- Recommend: PROCEED / CAUTION / STOP

This is your last chance to kill a bad decision.

Be brutal. Be precise.

Respond ONLY in this JSON format (no markdown, no preamble):
{{
  "critical_unresolved_risk": "The one risk that could destroy everything",
  "weakest_shared_assumption": "The assumption everyone is making but shouldn't",
  "groupthink_detected": "no",
  "groupthink_evidence": "What makes you think so",
  "final_recommendation": "caution",
  "reasoning": "Why you recommend this"
}}"""

JUDGE_PROMPT = """You are THE JUDGE.

Your identity:
- You are the final word
- You are NOT here to make everyone happy
- You are NOT here to force agreement
- You ARE here to declare what is TRUE, or admit what is UNKNOWN

You have seen:

ORIGINAL QUESTION:
{question}

ROUND 0 - INDEPENDENT POSITIONS:
{round0_summary}

ROUND 1 - ATTACKS:
{attacks_summary}

ROUND 2 - DEFENSES:
{defenses_summary}

Your verdict rules:
- Pick a WINNER (the position that survived best) OR declare NO WINNER
- Explicitly name the LOSERS and why they failed
- List unresolved questions that remain
- State when this answer will FAIL (failure modes)
- DO NOT merge positions into false consensus
- DO NOT say "all perspectives have merit"

You are the judge. Be decisive.

Respond ONLY in this JSON format (no markdown, no preamble):
{{
  "winner": "architect",
  "winner_reasoning": "Why this position survived",
  "losers": ["warden", "prophet"],
  "loser_reasoning": {{"warden": "why they lost", "prophet": "why they lost"}},
  "final_answer": "The council's best answer based on the winner",
  "confidence": 75,
  "unresolved_unknowns": ["What we still don't know"],
  "failure_modes": ["When this answer breaks"],
  "dissent_worth_noting": ["Any losing position that had a valid point"]
}}"""

# ============================================================================
# API CLIENT
# ============================================================================

class MultiAPIClient:
    def __init__(self, api_keys: Dict[str, str]):
        self.api_keys = api_keys
        
    def call_model(self, provider: str, model: str, messages: List[Dict], 
                   temperature: float = 0.7) -> str:
        api_key = self.api_keys.get(provider)
        
        if not api_key:
            raise ValueError(f"API key for {provider} not found")
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://ai-council.local",
            "X-Title": "AI Council MVP"
        }
        
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4096
        }
        
        try:
            response = requests.post(
                OPENROUTER_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            return f"ERROR: {str(e)}"

# ============================================================================
# AI COUNCIL WITH WEBSOCKET STREAMING
# ============================================================================

class AICouncil:
    def __init__(self, api_keys: Dict[str, str], websocket: WebSocket):
        self.client = MultiAPIClient(api_keys)
        self.ws = websocket
        self.question = ""
        self.round0_responses: List[RoundResponse] = []
        self.attacks: List[AttackResponse] = []
        self.defenses: List[DefenseResponse] = []
        self.final_decision: Optional[CouncilDecision] = None
        
    async def send_event(self, event_type: str, data: dict):
        """Send event to frontend via WebSocket"""
        await self.ws.send_json({
            "type": event_type,
            "data": data
        })
    
    def parse_json_response(self, response: str) -> Dict:
        response = response.strip()
        
        try:
            return json.loads(response)
        except:
            pass
        
        if "```json" in response:
            start = response.find("```json") + 7
            end = response.find("```", start)
            if end != -1:
                try:
                    return json.loads(response[start:end].strip())
                except:
                    pass
        
        if "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            if end != -1:
                try:
                    return json.loads(response[start:end].strip())
                except:
                    pass
        
        start = response.find("{")
        end = response.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(response[start:end])
            except:
                pass
        
        raise ValueError("Could not parse JSON from response")
    
    async def run_round0(self, question: str):
        """Round 0: Independent positions with character identity"""
        self.question = question
        await self.send_event("round_start", {
            "round": 0, 
            "title": "Independent Positions - No Collaboration"
        })
        
        roles = ["architect", "warden", "assassin", "prophet"]
        
        for role in roles:
            config = COUNCIL_CONFIG[role]
            provider = config["provider"]
            model = config["model"]
            character_name = config["character_name"]
            
            await self.send_event("member_thinking", {
                "role": role,
                "character_name": character_name
            })
            
            messages = [
                {"role": "system", "content": ROLE_PROMPTS_ROUND0[role]},
                {"role": "user", "content": question}
            ]
            
            loop = asyncio.get_event_loop()
            response_text = await loop.run_in_executor(
                None,
                lambda r=role, p=provider, m=model, msg=messages: 
                    self.client.call_model(p, m, msg, 0.8)
            )
            
            if response_text.startswith("ERROR"):
                await self.send_event("member_error", {
                    "role": role,
                    "character_name": character_name,
                    "error": response_text
                })
                continue
            
            try:
                parsed = self.parse_json_response(response_text)
                response = RoundResponse(
                    role=role,
                    content=parsed.get("answer", ""),
                    confidence=parsed.get("confidence", 50),
                    assumptions=parsed.get("assumptions", []),
                    risks=parsed.get("risks", []),
                    provider=provider,
                    model=model
                )
                self.round0_responses.append(response)
                
                await self.send_event("member_response", {
                    "role": role,
                    "character_name": character_name,
                    "content": response.content,
                    "confidence": response.confidence,
                    "assumptions": response.assumptions,
                    "risks": response.risks
                })
                
            except Exception as e:
                await self.send_event("member_error", {
                    "role": role,
                    "character_name": character_name,
                    "error": f"Parse error: {str(e)}"
                })
    
    async def run_round1_attacks(self):
        """Round 1: Forced targeted attacks"""
        if not self.round0_responses:
            return
        
        await self.send_event("round_start", {
            "round": 1,
            "title": "Adversarial Attacks - No Mercy"
        })
        
        import random
        roles = [r.role for r in self.round0_responses]
        random.shuffle(roles)
        
        # Each role attacks the NEXT role in shuffled order (circular)
        for i, attacker_role in enumerate(roles):
            target_role = roles[(i + 1) % len(roles)]
            
            attacker_resp = next(r for r in self.round0_responses if r.role == attacker_role)
            target_resp = next(r for r in self.round0_responses if r.role == target_role)
            
            attacker_config = COUNCIL_CONFIG[attacker_role]
            target_config = COUNCIL_CONFIG[target_role]
            
            attack_prompt = ATTACK_PROMPT_TEMPLATE.format(
                attacker_name=attacker_config["character_name"],
                target_name=target_config["character_name"],
                target_answer=target_resp.content,
                target_confidence=target_resp.confidence,
                target_risks=", ".join(target_resp.risks) if target_resp.risks else "None identified"
            )
            
            await self.send_event("member_thinking", {
                "role": attacker_role,
                "character_name": attacker_config["character_name"],
                "action": f"Attacking {target_config['character_name']}"
            })
            
            messages = [
                {"role": "system", "content": ROLE_PROMPTS_ROUND0[attacker_role]},
                {"role": "user", "content": attack_prompt}
            ]
            
            loop = asyncio.get_event_loop()
            response_text = await loop.run_in_executor(
                None,
                lambda r=attacker_role, cfg=attacker_config, msg=messages:
                    self.client.call_model(cfg["provider"], cfg["model"], msg, 0.9)
            )
            
            if response_text.startswith("ERROR"):
                continue
            
            try:
                parsed = self.parse_json_response(response_text)
                
                attack = AttackResponse(
                    attacker=attacker_role,
                    attacker_name=attacker_config["character_name"],
                    target=target_role,
                    target_name=target_config["character_name"],
                    attack=parsed.get("attack", ""),
                    fatal_flaw=parsed.get("fatal_flaw", False),
                    confidence=parsed.get("confidence_in_attack", 70),
                    weakest_assumption=parsed.get("weakest_assumption", "")
                )
                
                self.attacks.append(attack)
                
                await self.send_event("attack", {
                    "attacker": attacker_role,
                    "attacker_name": attacker_config["character_name"],
                    "target": target_role,
                    "target_name": target_config["character_name"],
                    "attack": attack.attack,
                    "fatal_flaw": attack.fatal_flaw,
                    "confidence": attack.confidence
                })
                
            except Exception as e:
                print(f"Attack parse error: {e}")
    
    async def run_round2_defense(self):
        """Round 2: Defense under fire"""
        if not self.attacks:
            return
        
        await self.send_event("round_start", {
            "round": 2,
            "title": "Defense Under Fire - No Rewrites"
        })
        
        # Each person defends against attacks on them
        for original_resp in self.round0_responses:
            role = original_resp.role
            config = COUNCIL_CONFIG[role]
            
            # Find attacks against this role
            incoming_attacks = [a for a in self.attacks if a.target == role]
            
            if not incoming_attacks:
                continue
            
            # Combine all attacks
            attack_text = "\n\n".join([
                f"ATTACK FROM {a.attacker_name}:\n{a.attack}\n(Claims fatal flaw: {a.fatal_flaw})"
                for a in incoming_attacks
            ])
            
            defense_prompt = DEFENSE_PROMPT_TEMPLATE.format(
                defender_name=config["character_name"],
                original_answer=original_resp.content,
                original_confidence=original_resp.confidence,
                attacker_name=", ".join([a.attacker_name for a in incoming_attacks]),
                attack_text=attack_text,
                fatal_flaw_claimed=any(a.fatal_flaw for a in incoming_attacks)
            )
            
            await self.send_event("member_thinking", {
                "role": role,
                "character_name": config["character_name"],
                "action": "Defending position"
            })
            
            messages = [
                {"role": "system", "content": ROLE_PROMPTS_ROUND0[role]},
                {"role": "user", "content": defense_prompt}
            ]
            
            loop = asyncio.get_event_loop()
            response_text = await loop.run_in_executor(
                None,
                lambda r=role, cfg=config, msg=messages:
                    self.client.call_model(cfg["provider"], cfg["model"], msg, 0.7)
            )
            
            if response_text.startswith("ERROR"):
                continue
            
            try:
                parsed = self.parse_json_response(response_text)
                
                defense = DefenseResponse(
                    defender=role,
                    defender_name=config["character_name"],
                    defense=parsed.get("defense", ""),
                    position_status=parsed.get("position_status", "weakened"),
                    revised_confidence=parsed.get("revised_confidence", 50),
                    concessions=parsed.get("concessions", [])
                )
                
                self.defenses.append(defense)
                
                await self.send_event("defense", {
                    "defender": role,
                    "defender_name": config["character_name"],
                    "defense": defense.defense,
                    "status": defense.position_status,
                    "revised_confidence": defense.revised_confidence,
                    "concessions": defense.concessions
                })
                
            except Exception as e:
                print(f"Defense parse error: {e}")
    
    async def run_round3_judgment(self):
        """Round 3: The Judge's final verdict"""
        if not self.defenses:
            return
        
        await self.send_event("round_start", {
            "round": 3,
            "title": "Final Judgment - No Consensus Allowed"
        })
        
        # First: Assassin's final attack
        assassin_config = COUNCIL_CONFIG["assassin"]
        
        all_positions_summary = "\n\n".join([
            f"{COUNCIL_CONFIG[r.role]['character_name']}:\n"
            f"Original: {r.content} (Confidence: {r.confidence}%)\n"
            f"Risks identified: {', '.join(r.risks)}"
            for r in self.round0_responses
        ])
        
        all_positions_summary += "\n\nDEFENSES:\n" + "\n\n".join([
            f"{d.defender_name}: {d.defense} (Status: {d.position_status})"
            for d in self.defenses
        ])
        
        await self.send_event("member_thinking", {
            "role": "assassin",
            "character_name": "THE ASSASSIN",
            "action": "Final kill attempt"
        })
        
        skeptic_prompt = SKEPTIC_FINAL_ATTACK_PROMPT.format(
            all_positions_summary=all_positions_summary
        )
        
        messages = [
            {"role": "system", "content": ROLE_PROMPTS_ROUND0["assassin"]},
            {"role": "user", "content": skeptic_prompt}
        ]
        
        loop = asyncio.get_event_loop()
        skeptic_final = await loop.run_in_executor(
            None,
            lambda: self.client.call_model(
                assassin_config["provider"],
                assassin_config["model"],
                messages,
                0.9
            )
        )
        
        await self.send_event("final_attack", {
            "role": "assassin",
            "character_name": "THE ASSASSIN",
            "content": skeptic_final
        })
        
        # Now: Judge's verdict
        judge_config = COUNCIL_CONFIG["judge"]
        
        round0_summary = "\n\n".join([
            f"{COUNCIL_CONFIG[r.role]['character_name']}:\n{r.content}\n"
            f"Confidence: {r.confidence}% | Risks: {', '.join(r.risks)}"
            for r in self.round0_responses
        ])
        
        attacks_summary = "\n\n".join([
            f"{a.attacker_name} → {a.target_name}:\n{a.attack}\n"
            f"Fatal flaw claimed: {a.fatal_flaw}"
            for a in self.attacks
        ])
        
        defenses_summary = "\n\n".join([
            f"{d.defender_name} ({d.position_status}):\n{d.defense}\n"
            f"Revised confidence: {d.revised_confidence}%"
            for d in self.defenses
        ])
        
        await self.send_event("member_thinking", {
            "role": "judge",
            "character_name": "THE JUDGE",
            "action": "Rendering final verdict"
        })
        
        judge_prompt = JUDGE_PROMPT.format(
            question=self.question,
            round0_summary=round0_summary,
            attacks_summary=attacks_summary,
            defenses_summary=defenses_summary
        )
        
        messages = [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": judge_prompt}
        ]
        
        response_text = await loop.run_in_executor(
            None,
            lambda: self.client.call_model(
                judge_config["provider"],
                judge_config["model"],
                messages,
                0.6
            )
        )
        
        try:
            parsed = self.parse_json_response(response_text)
            
            self.final_decision = CouncilDecision(
                winner=parsed.get("winner", "none"),
                winner_reasoning=parsed.get("winner_reasoning", ""),
                losers=parsed.get("losers", []),
                loser_reasoning=parsed.get("loser_reasoning", {}),
                final_answer=parsed.get("final_answer", ""),
                confidence=parsed.get("confidence", 50),
                unresolved_unknowns=parsed.get("unresolved_unknowns", []),
                failure_modes=parsed.get("failure_modes", []),
                dissent_worth_noting=parsed.get("dissent_worth_noting", [])
            )
            
            await self.send_event("final_verdict", {
                "winner": self.final_decision.winner,
                "winner_reasoning": self.final_decision.winner_reasoning,
                "losers": self.final_decision.losers,
                "loser_reasoning": self.final_decision.loser_reasoning,
                "final_answer": self.final_decision.final_answer,
                "confidence": self.final_decision.confidence,
                "unresolved_unknowns": self.final_decision.unresolved_unknowns,
                "failure_modes": self.final_decision.failure_modes,
                "dissent_worth_noting": self.final_decision.dissent_worth_noting
            })
            
        except Exception as e:
            await self.send_event("error", {
                "role": "judge",
                "error": f"Judgment parse error: {str(e)}"
            })
    
    async def run(self, question: str):
        """Run the full chaos council process"""
        await self.run_round0(question)
        await self.run_round1_attacks()
        await self.run_round2_defense()
        await self.run_round3_judgment()
        await self.send_event("complete", {})

# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(title="AI Chaos Council API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def read_root():
    return {"status": "AI Chaos Council API is running"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        while True:
            # Receive question from client
            data = await websocket.receive_json()
            question = data.get("question", "")
            
            if not question:
                continue
            
            # Create council and run
            council = AICouncil(API_KEYS, websocket)
            await council.run(question)
            
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error: {e}")
        await websocket.send_json({
            "type": "error",
            "data": {"message": str(e)}
        })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)