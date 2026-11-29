"""Settings for the single-node UD–ES TCP experiment."""

ES_NAMESPACE = "kv-es"
UD_NAMESPACE = "kv-ud"
ES_IP = "10.203.0.1"
UD_IP = "10.203.0.2"
VETH_PREFIX_LENGTH = 30
NETEM_DELAY = "2ms"
NETEM_RATE = "100mbit"
NAMESPACE_COMMAND = ("ip", "netns", "exec")
PORT = 38197
SOCKET_TIMEOUT = 300

PAIR = "1.7b-4b"
QA_JOB = "222976"
QA_REPORT = None
ADAPTERS = ("medqa_17b", "medqa")
CACHE_MIB = 512
REPAIR_FRACTION = 0.30
REPEATS = 2
MAPPER_ARTIFACT = None  # Fit once in this job, or set the completed artifact directory.
