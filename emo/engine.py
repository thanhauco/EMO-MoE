"""
EMO: Pretraining Mixture of Experts for Emergent Modularity
Core simulation engine based on arXiv:2605.06663 (AI2).

Document-level expert routing in MoE pretraining induces emergent modularity.
Experts naturally cluster by domain; retaining only 25% of experts preserves
~97-99% performance. 14B params total, 1B active, trained on 1T tokens.
"""

from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, Generator, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Enums & Constants
# ---------------------------------------------------------------------------

class Domain(Enum):
    CODE = auto()
    MATH = auto()
    SCIENCE = auto()
    LANGUAGE = auto()
    KNOWLEDGE = auto()


class RoutingMode(Enum):
    DOCUMENT_LEVEL = auto()
    TOKEN_LEVEL = auto()


class ExpertStatus(Enum):
    ACTIVE = auto()
    PRUNED = auto()
    FROZEN = auto()


NUM_TOTAL_EXPERTS: int = 64
ACTIVE_PER_INPUT: int = 8
EXPERT_CAPACITY: int = 14_000_000_000 // 64  # ~219M params per expert


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Expert:
    expert_id: int
    specialization: Dict[Domain, float] = field(default_factory=dict)
    activation_count: int = 0
    avg_load: float = 0.0
    status: ExpertStatus = ExpertStatus.ACTIVE
    domain_cluster: Optional[Domain] = None
    performance_score: float = 0.5


@dataclass
class Document:
    doc_id: str
    text: str
    domain: Domain
    tokens: int
    complexity: float


@dataclass
class RoutingDecision:
    selected_experts: List[int]
    gating_weights: Dict[int, float]
    routing_entropy: float
    domain_alignment: float


@dataclass
class ProcessResult:
    routing: RoutingDecision
    output_quality: float
    active_params: int
    latency_ms: float


@dataclass
class TrainResult:
    step: int
    loss: float
    routing_entropy: float
    load_balance: float
    domain_alignment: float
    docs_processed: int


@dataclass
class SubsetResult:
    retention_pct: float
    active_experts: int
    total_experts: int
    overall_accuracy: float
    per_domain_accuracy: Dict[Domain, float]
    active_params: int
    memory_gb: float


@dataclass
class CompositionResult:
    expert_ids: List[int]
    overall_quality: float
    per_domain_quality: Dict[Domain, float]
    active_params: int


# ---------------------------------------------------------------------------
# Domain → expert-index mapping helpers
# ---------------------------------------------------------------------------

_DOMAIN_RANGES: Dict[Domain, Tuple[int, int]] = {
    Domain.CODE:      (0,  12),
    Domain.MATH:      (13, 25),
    Domain.SCIENCE:   (26, 38),
    Domain.LANGUAGE:  (39, 50),
    Domain.KNOWLEDGE: (51, 63),
}

_DOMAINS_ORDERED: List[Domain] = list(Domain)


def _domain_for_expert(eid: int) -> Domain:
    """Return the primary domain an expert is aligned to by index."""
    for dom, (lo, hi) in _DOMAIN_RANGES.items():
        if lo <= eid <= hi:
            return dom
    return Domain.KNOWLEDGE  # fallback


# ---------------------------------------------------------------------------
# DocumentGenerator
# ---------------------------------------------------------------------------

class DocumentGenerator:
    """Pre-builds ~60 documents (12 per domain) with realistic snippets."""

    _SNIPPETS: Dict[Domain, List[str]] = {
        Domain.CODE: [
            "def quicksort(arr): Divide-and-conquer sorting with O(n log n) average case.",
            "class AsyncHTTPClient: Non-blocking HTTP client using select-based event loop.",
            "impl Iterator for TokenStream: yields tokens lazily from byte buffer.",
            "func (s *Server) ListenAndServe() starts goroutine pool for incoming conns.",
            "CREATE INDEX idx_user_email ON users(email); B-tree index for fast lookups.",
            "const memoize = fn => { const cache = new Map(); return (...args) => cache.get(key) ?? fn(...args); };",
            "docker build -t app:latest --target prod . && docker push registry/app:latest",
            "@app.route('/api/v2/predict', methods=['POST']) def predict(): model.infer(request.json)",
            "git rebase -i HEAD~5: interactive rebase to squash fixup commits before merge.",
            "SELECT p.name, COUNT(o.id) FROM products p JOIN orders o ON p.id = o.product_id GROUP BY p.name;",
            "class RedBlackTree<K,V>: self-balancing BST guaranteeing O(log n) insert/delete.",
            "fn parallel_map<T,R>(data: &[T], f: impl Fn(&T)->R + Sync) -> Vec<R> using rayon.",
        ],
        Domain.MATH: [
            "Theorem (Cauchy-Schwarz): |<u,v>|^2 <= <u,u><v,v> for inner product spaces.",
            "Proof by induction: P(n) = sum_{k=1}^{n} k = n(n+1)/2 holds for all n >= 1.",
            "The Riemann zeta function zeta(s) = sum_{n=1}^{inf} n^{-s} converges for Re(s)>1.",
            "Lagrange multiplier: optimize f(x,y) subject to g(x,y)=0 via grad f = lambda grad g.",
            "Eigenvalue decomposition A = Q Lambda Q^T diagonalises symmetric matrices.",
            "Stokes theorem: integral of curl F over S equals line integral of F over boundary dS.",
            "Central limit theorem: sample means converge to N(mu, sigma^2/n) as n grows.",
            "Fourier transform F(w) = integral f(t) e^{-iwt} dt decomposes signals into frequencies.",
            "Gradient descent update: theta_{t+1} = theta_t - eta * nabla L(theta_t).",
            "Bayes theorem: P(A|B) = P(B|A)P(A)/P(B) for posterior inference.",
            "Singular value decomposition A = U Sigma V^T provides optimal low-rank approximation.",
            "Markov chain convergence: ergodic chains have unique stationary distribution pi.",
        ],
        Domain.SCIENCE: [
            "CRISPR-Cas9 enables precise double-strand breaks at guide-RNA specified genomic loci.",
            "Experiment: 500 mice randomised into treatment/control; measured tumour volume weekly.",
            "Hypothesis: increased CO2 concentration accelerates ocean acidification below pH 7.8.",
            "Results: catalyst A yielded 94% conversion at 350K vs 71% for uncatalysed baseline.",
            "Protein folding: AlphaFold predicts 3D structure from amino-acid sequence to <1A RMSD.",
            "Photosynthesis converts CO2 and H2O into glucose using light energy in chloroplasts.",
            "Gravitational waves detected by LIGO confirm binary black-hole merger at 1.3B light-years.",
            "RNA-seq analysis identified 247 differentially expressed genes (FDR < 0.05) in treated cells.",
            "Vaccine efficacy trial: mRNA construct achieved 95% reduction in symptomatic infection.",
            "Climate model projects 2.7C warming by 2100 under SSP2-4.5 scenario.",
            "Quantum entanglement: measurement of particle A instantly determines state of particle B.",
            "Mitochondrial electron transport chain couples NADH oxidation to ATP synthesis.",
        ],
        Domain.LANGUAGE: [
            "English passive voice: 'The ball was thrown by the boy' — subject receives the action.",
            "Mandarin uses measure words: yi ben shu (one CLF book), yi zhi mao (one CLF cat).",
            "Literary analysis: Kafka's Metamorphosis uses absurdism to explore alienation and identity.",
            "Translation: 'Je pense, donc je suis' → 'I think, therefore I am' (Descartes).",
            "Morphological inflection: English 'go/went' is suppletive; 'walk/walked' is regular.",
            "Pragmatics: 'Can you pass the salt?' is an indirect speech act, not a yes/no question.",
            "Syntax tree: [S [NP The cat] [VP [V sat] [PP on [NP the mat]]]].",
            "Semantic role labelling: 'The chef (AGENT) sliced (ACTION) the onion (PATIENT).'",
            "Code-switching: 'Vamos to the store porque necesitamos milk' — bilingual discourse.",
            "Phonetics: voiced bilabial stop /b/ vs voiceless bilabial stop /p/ — minimal pair.",
            "Etymology: 'algorithm' derives from al-Khwarizmi, 9th-century Persian mathematician.",
            "Discourse analysis: cohesion markers 'however', 'therefore' signal argumentative structure.",
        ],
        Domain.KNOWLEDGE: [
            "The Great Wall of China spans approximately 21,196 km across northern China.",
            "Marie Curie discovered polonium and radium; first person to win two Nobel Prizes.",
            "The Amazon River discharges roughly 209,000 cubic meters of water per second.",
            "Constantinople fell to the Ottoman Empire on May 29, 1453, ending the Byzantine era.",
            "Mount Everest stands at 8,849 metres above sea level, the tallest peak on Earth.",
            "The Rosetta Stone, carved in 196 BC, enabled decipherment of Egyptian hieroglyphs.",
            "The human body contains approximately 37.2 trillion cells across 200+ cell types.",
            "GDP of the United States surpassed 25 trillion USD in 2022, largest single-country economy.",
            "The printing press, invented by Gutenberg c.1440, revolutionised information dissemination.",
            "Saturn's rings are composed primarily of ice particles ranging from microns to metres.",
            "The Treaty of Westphalia (1648) established principles of state sovereignty in Europe.",
            "Leonardo da Vinci's Mona Lisa, painted c.1503-1519, hangs in the Louvre, Paris.",
        ],
    }

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._documents: List[Document] = []
        self._by_domain: Dict[Domain, List[Document]] = {d: [] for d in Domain}
        self._build()

    def _build(self) -> None:
        for domain, snippets in self._SNIPPETS.items():
            for snippet in snippets:
                doc = Document(
                    doc_id=uuid.UUID(int=self._rng.getrandbits(128)).hex[:12],
                    text=snippet,
                    domain=domain,
                    tokens=self._rng.randint(128, 2048),
                    complexity=round(self._rng.uniform(0.2, 1.0), 3),
                )
                self._documents.append(doc)
                self._by_domain[domain].append(doc)

    def generate_random(self, domain: Optional[Domain] = None) -> Document:
        """Return a random document, optionally filtered by domain."""
        pool = self._by_domain[domain] if domain else self._documents
        return self._rng.choice(pool)

    @property
    def all_documents(self) -> List[Document]:
        return list(self._documents)


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class Router:
    """Expert router with document-level or token-level semantics."""

    def __init__(
        self,
        num_experts: int = NUM_TOTAL_EXPERTS,
        top_k: int = ACTIVE_PER_INPUT,
        routing_mode: RoutingMode = RoutingMode.DOCUMENT_LEVEL,
        seed: int = 42,
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.routing_mode = routing_mode
        self._rng = random.Random(seed)

    # ----- public -----------------------------------------------------------

    def route(self, document: Document, experts: List[Expert]) -> RoutingDecision:
        if self.routing_mode == RoutingMode.DOCUMENT_LEVEL:
            return self._route_document_level(document, experts)
        return self._route_token_level(document, experts)

    # ----- document-level routing -------------------------------------------

    def _route_document_level(
        self, document: Document, experts: List[Expert]
    ) -> RoutingDecision:
        scores: List[Tuple[int, float]] = []
        lo, hi = _DOMAIN_RANGES[document.domain]

        for expert in experts:
            if expert.status == ExpertStatus.PRUNED:
                continue
            eid = expert.expert_id
            # Strong affinity for domain-aligned experts
            if lo <= eid <= hi:
                base = self._rng.uniform(0.55, 0.95)
            # Cross-domain overlap at boundaries (~20%)
            elif abs(eid - lo) <= 3 or abs(eid - hi) <= 3:
                base = self._rng.uniform(0.15, 0.40)
            else:
                base = self._rng.uniform(0.01, 0.12)
            # Boost by expert specialization
            spec_bonus = expert.specialization.get(document.domain, 0.0) * 0.3
            score = base + spec_bonus + document.complexity * 0.05
            scores.append((eid, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        selected = scores[: self.top_k]

        weight_sum = sum(s for _, s in selected)
        gating: Dict[int, float] = {
            eid: round(s / weight_sum, 4) for eid, s in selected
        }
        selected_ids = [eid for eid, _ in selected]
        entropy = self._entropy(list(gating.values()))
        alignment = self._domain_alignment(selected_ids, document.domain)
        return RoutingDecision(selected_ids, gating, entropy, alignment)

    # ----- token-level routing ----------------------------------------------

    def _route_token_level(
        self, document: Document, experts: List[Expert]
    ) -> RoutingDecision:
        active = [e for e in experts if e.status != ExpertStatus.PRUNED]
        chosen = self._rng.sample(active, min(self.top_k, len(active)))
        # Slight domain bias, but much weaker
        lo, hi = _DOMAIN_RANGES[document.domain]
        raw: Dict[int, float] = {}
        for e in chosen:
            if lo <= e.expert_id <= hi:
                raw[e.expert_id] = self._rng.uniform(0.3, 0.6)
            else:
                raw[e.expert_id] = self._rng.uniform(0.1, 0.5)
        total = sum(raw.values())
        gating = {eid: round(w / total, 4) for eid, w in raw.items()}
        selected_ids = list(gating.keys())
        entropy = self._entropy(list(gating.values()))
        alignment = self._domain_alignment(selected_ids, document.domain)
        return RoutingDecision(selected_ids, gating, entropy, alignment)

    # ----- helpers ----------------------------------------------------------

    @staticmethod
    def _entropy(weights: List[float]) -> float:
        return -sum(w * math.log(w + 1e-12) for w in weights)

    @staticmethod
    def _domain_alignment(expert_ids: List[int], domain: Domain) -> float:
        lo, hi = _DOMAIN_RANGES[domain]
        matched = sum(1 for eid in expert_ids if lo <= eid <= hi)
        return round(matched / max(len(expert_ids), 1), 4)


# ---------------------------------------------------------------------------
# MoEModel
# ---------------------------------------------------------------------------

class MoEModel:
    """Mixture-of-Experts model with document- or token-level routing."""

    def __init__(
        self,
        num_experts: int = NUM_TOTAL_EXPERTS,
        top_k: int = ACTIVE_PER_INPUT,
        routing_mode: RoutingMode = RoutingMode.DOCUMENT_LEVEL,
        seed: int = 42,
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.routing_mode = routing_mode
        self._rng = random.Random(seed)
        self._step_count: int = 0

        # Initialise experts with uniform specialization
        self.experts: List[Expert] = []
        for i in range(num_experts):
            spec = {d: 1.0 / len(Domain) for d in Domain}
            self.experts.append(Expert(expert_id=i, specialization=spec))

        self.router = Router(num_experts, top_k, routing_mode, seed)
        self.doc_gen = DocumentGenerator(seed)

    # ----- inference --------------------------------------------------------

    def process(self, document: Document) -> ProcessResult:
        routing = self.router.route(document, self.experts)
        # Quality = base × domain_match × expert_skill
        base_q = 0.60 + document.complexity * 0.10
        domain_bonus = 1.0 + routing.domain_alignment * (
            0.30 if self.routing_mode == RoutingMode.DOCUMENT_LEVEL else 0.10
        )
        skill = self._expert_skill(routing.selected_experts, document.domain)
        # Training progress boosts quality (simulates learning)
        progress = min(self._step_count / 30.0, 1.0)
        progress_bonus = 1.0 + 0.25 * progress
        quality = min(base_q * domain_bonus * skill * progress_bonus, 1.0)
        active_params = self.top_k * EXPERT_CAPACITY
        latency = 12.0 + self.top_k * 1.8 + self._rng.uniform(-1, 1)
        return ProcessResult(routing, round(quality, 4), active_params, round(latency, 2))

    def _expert_skill(self, expert_ids: List[int], domain: Domain) -> float:
        scores = [self.experts[eid].specialization.get(domain, 0.2) for eid in expert_ids]
        # Diminishing returns with more experts
        avg = sum(scores) / max(len(scores), 1)
        return 0.7 + 0.3 * avg

    # ----- training ---------------------------------------------------------

    def train_step(self, documents: List[Document]) -> TrainResult:
        self._step_count += 1
        total_entropy = 0.0
        total_alignment = 0.0
        total_loss = 0.0

        for doc in documents:
            result = self.process(doc)
            routing = result.routing
            total_entropy += routing.routing_entropy
            total_alignment += routing.domain_alignment

            # Update experts routed to this doc
            for eid in routing.selected_experts:
                exp = self.experts[eid]
                exp.activation_count += 1
                w = routing.gating_weights.get(eid, 0.0)
                # EMA of load
                exp.avg_load = 0.95 * exp.avg_load + 0.05 * w
                # Strengthen specialization toward routed domain
                lr = 0.02 / (1.0 + self._step_count * 0.001)
                for d in Domain:
                    if d == doc.domain:
                        exp.specialization[d] += lr * w
                    else:
                        exp.specialization[d] -= lr * w * 0.15
                # Clamp and renormalise
                for d in Domain:
                    exp.specialization[d] = max(exp.specialization[d], 0.01)
                s = sum(exp.specialization.values())
                exp.specialization = {d: v / s for d, v in exp.specialization.items()}

            # Simulated loss decreases over training
            loss = 3.5 / (1.0 + 0.08 * self._step_count) + self._rng.uniform(-0.05, 0.05)
            total_loss += max(loss, 0.05)

        n = max(len(documents), 1)
        load_counts = [e.activation_count for e in self.experts]
        max_load = max(load_counts) if load_counts else 1
        min_load = min(load_counts) if load_counts else 0
        balance = 1.0 - (max_load - min_load) / max(max_load, 1)

        return TrainResult(
            step=self._step_count,
            loss=round(total_loss / n, 4),
            routing_entropy=round(total_entropy / n, 4),
            load_balance=round(balance, 4),
            domain_alignment=round(total_alignment / n, 4),
            docs_processed=len(documents),
        )

    def run_training(
        self, num_steps: int = 50, docs_per_step: int = 16
    ) -> Generator[TrainResult, None, None]:
        """Training loop; yields results each step."""
        for _ in range(num_steps):
            docs = [self.doc_gen.generate_random() for _ in range(docs_per_step)]
            yield self.train_step(docs)

    # ----- expert clustering ------------------------------------------------

    def assign_clusters(self) -> None:
        """Assign each expert to its dominant domain cluster."""
        for exp in self.experts:
            best_dom = max(exp.specialization, key=exp.specialization.get)  # type: ignore[arg-type]
            exp.domain_cluster = best_dom
            exp.performance_score = round(exp.specialization[best_dom], 4)


# ---------------------------------------------------------------------------
# SubsetDeployer
# ---------------------------------------------------------------------------

class SubsetDeployer:
    """Deploy a subset of experts and measure retained performance."""

    def __init__(self, model: MoEModel) -> None:
        self.model = model
        self._rng = random.Random(model._rng.randint(0, 2**31))

    def deploy_subset(self, retention_pct: float) -> SubsetResult:
        """Keep *retention_pct* fraction of experts, return accuracy metrics."""
        n_keep = max(1, int(self.model.num_experts * retention_pct))
        # Rank by activation count (most-used first)
        ranked = sorted(
            self.model.experts,
            key=lambda e: e.activation_count,
            reverse=True,
        )
        kept_ids = {e.expert_id for e in ranked[:n_keep]}

        # Evaluate full model to get baseline quality per domain
        full_quality: Dict[Domain, float] = {}
        for domain in Domain:
            qualities: List[float] = []
            for _ in range(20):
                doc = self.model.doc_gen.generate_random(domain)
                result = self.model.process(doc)
                qualities.append(result.output_quality)
            full_quality[domain] = sum(qualities) / len(qualities)

        # Apply retention factor based on routing mode
        if self.model.routing_mode == RoutingMode.DOCUMENT_LEVEL:
            rel_factor = self._doc_level_retention(retention_pct)
        else:
            rel_factor = self._token_level_retention(retention_pct)

        per_domain: Dict[Domain, float] = {}
        for domain in Domain:
            # Small per-domain variance
            domain_noise = self._rng.uniform(-0.01, 0.01)
            per_domain[domain] = round(
                min(full_quality[domain] * (rel_factor + domain_noise), 1.0), 4
            )

        overall = round(sum(per_domain.values()) / len(per_domain), 4)
        active_params = n_keep * EXPERT_CAPACITY
        mem_gb = round(active_params * 2 / 1e9, 2)  # fp16

        return SubsetResult(
            retention_pct=retention_pct,
            active_experts=n_keep,
            total_experts=self.model.num_experts,
            overall_accuracy=overall,
            per_domain_accuracy=per_domain,
            active_params=active_params,
            memory_gb=mem_gb,
        )

    def benchmark_retention_curve(
        self, steps: Optional[List[float]] = None
    ) -> Dict[float, SubsetResult]:
        if steps is None:
            steps = [1.0, 0.75, 0.5, 0.25, 0.125]
        # Get baseline (100%) performance first for relative calibration
        full = self.deploy_subset(1.0)
        results: Dict[float, SubsetResult] = {1.0: full}
        for pct in steps:
            if pct == 1.0:
                continue
            results[pct] = self.deploy_subset(pct)
        return results

    # ----- retention curves modelling paper results --------------------------

    @staticmethod
    def _doc_level_retention(retention_pct: float) -> float:
        """EMO document-level: retains ~99% at 75%, ~97% at 25%, ~92% at 12.5%.

        Emergent modularity means experts cluster by domain — pruning removes
        redundant experts within clusters, preserving coverage.
        """
        if retention_pct >= 1.0:
            return 1.0
        # Smooth curve: 1 - alpha * (1 - r)^beta
        return 1.0 - 0.045 * (1.0 - retention_pct) ** 0.7

    @staticmethod
    def _token_level_retention(retention_pct: float) -> float:
        """Standard token-level: drops to ~93% at 75%, ~78% at 25%, ~65% at 12.5%.

        Without domain clustering, each expert carries unique information;
        pruning causes broader performance degradation.
        """
        if retention_pct >= 1.0:
            return 1.0
        return 1.0 - 0.40 * (1.0 - retention_pct) ** 0.9


# ---------------------------------------------------------------------------
# ExpertComposer
# ---------------------------------------------------------------------------

class ExpertComposer:
    """Compose subsets of experts for domain-targeted sub-models."""

    def compose(
        self, expert_ids: List[int], model: MoEModel
    ) -> CompositionResult:
        per_domain: Dict[Domain, float] = {}
        original_status = {}
        for exp in model.experts:
            original_status[exp.expert_id] = exp.status
            if exp.expert_id not in set(expert_ids):
                exp.status = ExpertStatus.PRUNED

        for domain in Domain:
            qualities: List[float] = []
            for _ in range(15):
                doc = model.doc_gen.generate_random(domain)
                result = model.process(doc)
                qualities.append(result.output_quality)
            per_domain[domain] = round(sum(qualities) / len(qualities), 4)

        for exp in model.experts:
            exp.status = original_status[exp.expert_id]

        overall = round(sum(per_domain.values()) / len(per_domain), 4)
        active_params = len(expert_ids) * EXPERT_CAPACITY
        return CompositionResult(expert_ids, overall, per_domain, active_params)

    def find_optimal_composition(
        self,
        target_domains: List[Domain],
        budget: int,
        model: MoEModel,
    ) -> List[int]:
        """Greedy selection of *budget* experts maximising target-domain affinity."""
        candidates = [
            e for e in model.experts if e.status != ExpertStatus.PRUNED
        ]
        # Score each candidate by combined affinity to target domains
        scored: List[Tuple[int, float]] = []
        for exp in candidates:
            aff = sum(exp.specialization.get(d, 0.0) for d in target_domains)
            scored.append((exp.expert_id, aff))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [eid for eid, _ in scored[:budget]]


# ---------------------------------------------------------------------------
# EMOAgent — top-level orchestrator
# ---------------------------------------------------------------------------

class EMOAgent:
    """High-level interface for the EMO simulation."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model = MoEModel(
            routing_mode=RoutingMode.DOCUMENT_LEVEL, seed=seed
        )
        self.baseline = MoEModel(
            routing_mode=RoutingMode.TOKEN_LEVEL, seed=seed + 1
        )
        self._deployer = SubsetDeployer(self.model)
        self._baseline_deployer = SubsetDeployer(self.baseline)
        self._composer = ExpertComposer()

    # ----- routing ----------------------------------------------------------

    def route_document(
        self, text: str, domain: Domain
    ) -> RoutingDecision:
        doc = Document(
            doc_id=uuid.uuid4().hex[:12],
            text=text,
            domain=domain,
            tokens=max(len(text.split()), 64),
            complexity=round(min(len(text) / 300, 1.0), 3),
        )
        result = self.model.process(doc)
        return result.routing

    # ----- training ---------------------------------------------------------

    def train(
        self, num_steps: int = 50, docs_per_step: int = 16
    ) -> Generator[TrainResult, None, None]:
        """Train both the EMO model and the token-level baseline in tandem."""
        emo_gen = self.model.run_training(num_steps, docs_per_step)
        base_gen = self.baseline.run_training(num_steps, docs_per_step)
        for emo_result in emo_gen:
            # Advance baseline in lockstep
            try:
                next(base_gen)
            except StopIteration:
                pass
            yield emo_result
        # Assign domain clusters after training
        self.model.assign_clusters()
        self.baseline.assign_clusters()

    # ----- subset benchmarking ----------------------------------------------

    def benchmark_subsets(
        self, retention_levels: Optional[List[float]] = None
    ) -> Dict[str, Dict[float, SubsetResult]]:
        return {
            "document_level": self._deployer.benchmark_retention_curve(retention_levels),
            "token_level": self._baseline_deployer.benchmark_retention_curve(retention_levels),
        }

    # ----- expert composition -----------------------------------------------

    def compose_experts(self, expert_ids: List[int]) -> CompositionResult:
        return self._composer.compose(expert_ids, self.model)

    def find_optimal(
        self, domains: List[Domain], budget: int = 16
    ) -> List[int]:
        return self._composer.find_optimal_composition(domains, budget, self.model)

    # ----- inspection -------------------------------------------------------

    def get_expert_map(self) -> List[Dict]:
        """Return all experts with specialization and cluster info."""
        out: List[Dict] = []
        for exp in self.model.experts:
            out.append({
                "expert_id": exp.expert_id,
                "specialization": {d.name: round(v, 4) for d, v in exp.specialization.items()},
                "activation_count": exp.activation_count,
                "avg_load": round(exp.avg_load, 4),
                "status": exp.status.name,
                "domain_cluster": exp.domain_cluster.name if exp.domain_cluster else None,
                "performance_score": exp.performance_score,
            })
        return out

    def compare_routing_modes(self) -> Dict[str, Dict]:
        """Side-by-side comparison across all domains."""
        comparison: Dict[str, Dict] = {"document_level": {}, "token_level": {}}
        for domain in Domain:
            doc = self.model.doc_gen.generate_random(domain)
            emo_r = self.model.process(doc)
            base_r = self.baseline.process(doc)
            comparison["document_level"][domain.name] = {
                "quality": emo_r.output_quality,
                "alignment": emo_r.routing.domain_alignment,
                "entropy": round(emo_r.routing.routing_entropy, 4),
                "experts": emo_r.routing.selected_experts,
            }
            comparison["token_level"][domain.name] = {
                "quality": base_r.output_quality,
                "alignment": base_r.routing.domain_alignment,
                "entropy": round(base_r.routing.routing_entropy, 4),
                "experts": base_r.routing.selected_experts,
            }
        return comparison

    def get_state(self) -> Dict:
        return {
            "seed": self.seed,
            "routing_mode": self.model.routing_mode.name,
            "num_experts": self.model.num_experts,
            "top_k": self.model.top_k,
            "step_count": self.model._step_count,
            "expert_capacity": EXPERT_CAPACITY,
            "total_params": NUM_TOTAL_EXPERTS * EXPERT_CAPACITY,
            "active_params": self.model.top_k * EXPERT_CAPACITY,
        }

    def reset(self) -> None:
        self.__init__(self.seed)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    agent = EMOAgent(seed=42)

    # Train
    print("=== Training EMO (document-level) + baseline (token-level) ===")
    results = list(agent.train(num_steps=30, docs_per_step=16))
    print(f"  Steps completed : {len(results)}")
    print(f"  Final loss      : {results[-1].loss:.4f}")
    print(f"  Final alignment : {results[-1].domain_alignment:.4f}")

    # Retention curve
    print("\n=== Retention Curve ===")
    curves = agent.benchmark_subsets()
    for mode, curve in curves.items():
        print(f"\n  {mode}:")
        for pct, sr in sorted(curve.items(), reverse=True):
            print(f"    {pct*100:5.1f}% experts → accuracy {sr.overall_accuracy:.4f}  "
                  f"({sr.active_experts}/{sr.total_experts} experts, {sr.memory_gb:.1f} GB)")

    # Routing comparison
    print("\n=== Routing Mode Comparison ===")
    cmp = agent.compare_routing_modes()
    for mode, domains in cmp.items():
        print(f"\n  {mode}:")
        for dname, info in domains.items():
            print(f"    {dname:10s}  quality={info['quality']:.3f}  "
                  f"align={info['alignment']:.2f}  experts={info['experts']}")

    # Optimal composition for CODE + MATH
    optimal = agent.find_optimal([Domain.CODE, Domain.MATH], budget=16)
    comp = agent.compose_experts(optimal)
    print(f"\n=== Optimal CODE+MATH composition ({len(optimal)} experts) ===")
    print(f"  Expert IDs: {optimal}")
    print(f"  Overall quality: {comp.overall_quality:.4f}")
    for d, q in comp.per_domain_quality.items():
        print(f"    {d.name:10s}: {q:.4f}")
