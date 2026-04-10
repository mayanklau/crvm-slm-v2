"""CRVM-domain knowledge used to generate synthetic training data.

This module is the *grounding* for the SLM. Everything here is anchored to the
terminology used by the crvm-agent-v2 repo: FAIR (LEF, LM, ALE, VaR), SSVC-style
prioritization verdicts (act/attend/track*/track), asset criticality tiers,
exposure zones, MITRE ATT&CK techniques, and scanner families.

No external data is required — this runs air-gapped, matching the repo's
offline-first posture.
"""
from __future__ import annotations

# ---------- Enumerations mirroring crvm_agent.domain.enums ----------

SEVERITIES = ["critical", "high", "medium", "low"]

CRITICALITY_TIERS = [
    ("tier_0", "mission-critical core banking", 5.0),
    ("tier_1", "business-critical revenue", 3.0),
    ("tier_2", "business-important internal", 2.0),
    ("tier_3", "supporting", 1.2),
    ("tier_4", "development sandbox", 0.5),
]

EXPOSURE_ZONES = [
    ("internet_facing", 3.0),
    ("dmz", 2.0),
    ("internal", 1.0),
    ("air_gapped", 0.3),
]

VERDICTS = ["act", "attend", "track*", "track"]

STATUSES = [
    "open", "triaged", "in_remediation", "remediated",
    "risk_accepted", "false_positive",
]

SCANNERS = ["tenable", "qualys", "rapid7", "nessus", "openvas"]

# MITRE ATT&CK techniques seen in vuln-management contexts
MITRE_TTPS = [
    ("T1190", "Exploit Public-Facing Application"),
    ("T1133", "External Remote Services"),
    ("T1210", "Exploitation of Remote Services"),
    ("T1068", "Exploitation for Privilege Escalation"),
    ("T1203", "Exploitation for Client Execution"),
    ("T1059", "Command and Scripting Interpreter"),
    ("T1566", "Phishing"),
    ("T1078", "Valid Accounts"),
    ("T1110", "Brute Force"),
    ("T1486", "Data Encrypted for Impact"),
    ("T1195", "Supply Chain Compromise"),
    ("T1021", "Remote Services"),
]

# Common CWEs
CWES = [
    ("CWE-79", "Cross-site Scripting"),
    ("CWE-89", "SQL Injection"),
    ("CWE-22", "Path Traversal"),
    ("CWE-78", "OS Command Injection"),
    ("CWE-502", "Deserialization of Untrusted Data"),
    ("CWE-787", "Out-of-bounds Write"),
    ("CWE-125", "Out-of-bounds Read"),
    ("CWE-20", "Improper Input Validation"),
    ("CWE-287", "Improper Authentication"),
    ("CWE-798", "Use of Hard-coded Credentials"),
    ("CWE-352", "Cross-Site Request Forgery"),
    ("CWE-434", "Unrestricted Upload of File with Dangerous Type"),
    ("CWE-611", "XML External Entity"),
    ("CWE-918", "Server-Side Request Forgery"),
]

# Representative vulnerable product families
PRODUCTS = [
    "Apache HTTP Server", "nginx", "OpenSSL", "OpenSSH", "Microsoft Exchange",
    "Microsoft IIS", "Windows Server", "Linux kernel", "VMware vCenter",
    "Citrix ADC", "Fortinet FortiGate", "Palo Alto PAN-OS", "Cisco IOS XE",
    "Atlassian Confluence", "Jenkins", "GitLab CE", "Oracle WebLogic",
    "Apache Log4j", "Apache Struts", "Spring Framework", "PostgreSQL",
    "MySQL", "MongoDB", "Redis", "Elasticsearch", "Kubernetes API server",
    "Docker Engine", "HAProxy", "F5 BIG-IP",
]

ASSET_ROLES = [
    "payment-gateway", "core-banking-ledger", "internet-banking-web",
    "mobile-banking-api", "customer-portal", "swift-adapter", "atm-controller",
    "fraud-detection-engine", "loan-origination-db", "treasury-risk-engine",
    "data-warehouse", "identity-provider", "jump-host", "ci-cd-runner",
    "developer-workstation", "backup-orchestrator", "monitoring-collector",
    "email-gateway", "vpn-concentrator", "load-balancer",
]

BUSINESS_UNITS = [
    "Retail Banking", "Corporate Banking", "Treasury", "Risk", "Compliance",
    "Payments", "Digital Channels", "Cards", "Wealth Management", "Operations",
]

REGULATIONS = [
    "RBI Cyber Security Framework", "DPDPA 2023", "PCI DSS 4.0", "SOX",
    "ISO 27001", "NIST CSF", "SEBI CSCRF", "EU AI Act", "GDPR",
]

REMEDIATION_ACTIONS = [
    "apply vendor patch {version}",
    "upgrade to {product} {version}",
    "disable the vulnerable {component} module until patched",
    "apply virtual patch via WAF rule blocking {pattern}",
    "restrict network exposure via ACL to management subnets only",
    "rotate affected credentials and revoke existing sessions",
    "enable MFA enforcement on the affected service",
    "deploy compensating EDR detection for {ttp}",
    "migrate workload off the end-of-life platform",
    "isolate the asset pending change-window approval",
]

PATCH_VERSIONS = ["2.4.62", "1.25.4", "3.0.13", "9.6p1", "15.0-U2", "7.4.19", "11.0.3"]
COMPONENTS = ["mod_ssl", "phpmyadmin", "REST API", "admin console", "SNMP service",
              "JMX endpoint", "RDP", "SMBv1", "WebDAV"]
PATTERNS = ["/admin/*", "%00", "JNDI lookups", "SSTI payloads", "null-byte injection"]

# Narrative connectives for variety
RATIONALE_STEMS = [
    "Given the asset is {exposure} and classified as {tier}",
    "Because the underlying CVE appears in CISA KEV",
    "Considering the EPSS percentile of {epss_pct:.0f}%",
    "With a CVSS base score of {cvss:.1f}",
    "In light of observed {ttp} activity",
    "Because the affected workload processes {bu} data",
]

CRQ_CLAUSES = [
    "the FAIR Monte Carlo simulation projects an annualised loss expectancy of ${ale:,.0f}",
    "VaR at 95% reaches ${var95:,.0f}, which exceeds the HITL threshold",
    "the median single-loss magnitude is estimated at ${slm:,.0f} per event",
    "loss event frequency is modelled with a PERT of ({lef_min:.2f}, {lef_ml:.2f}, {lef_max:.2f})",
    "the portfolio tail (p99) reaches ${p99:,.0f} under current controls",
]

VERDICT_RATIONALE = {
    "act": "This item requires immediate action — patch or mitigate within the change-freeze override window.",
    "attend": "This item should enter the next scheduled remediation sprint with engineering ownership.",
    "track*": "This item is deferred but must be re-evaluated when exposure or exploit signals change.",
    "track": "This item is acknowledged and logged; no active work is required at this time.",
}

GOVERNANCE_TEMPLATES = [
    "Risk acceptance for {vid} is BLOCKED: residual ALE ${ale:,.0f} exceeds the ${threshold:,.0f} HITL threshold. Escalate to the CISO review board.",
    "Risk acceptance for {vid} is eligible for auto-approval: residual ALE ${ale:,.0f} is within the ${threshold:,.0f} HITL threshold. Logged for audit.",
    "Governance decision on {vid}: APPROVED with 90-day compensating control review. Owner: {owner}.",
    "Governance decision on {vid}: REJECTED — insufficient justification against {reg}. Owner: {owner}.",
]

REMEDIATION_DRAFT_TEMPLATES = [
    "Remediation plan for {vid} on {host}:\n1. {action1}\n2. {action2}\n3. Validate via re-scan and close the ticket when {product} reports clean.",
    "Proposed fix for {vid}: {action1}. Rollback plan: snapshot-and-restore on {host}. ITSM: open Change Request referencing {cve}.",
    "Recommended remediation for {host} ({cve}): {action1}; then {action2}. SLA: {sla} days based on verdict '{verdict}'.",
]

EXEC_SUMMARY_TEMPLATES = [
    "Portfolio posture for {bu}: {n_crit} critical and {n_high} high findings open. "
    "Aggregate ALE ${total_ale:,.0f}, VaR95 ${var95:,.0f}. "
    "Top driver: {top_product} exposed on {exposure} assets.",
    "This week's CRVM pipeline processed {n_vulns} findings across {n_assets} assets. "
    "{n_act} required immediate action; {n_attend} entered the next sprint. "
    "Residual risk is concentrated in the {bu} business unit.",
]
