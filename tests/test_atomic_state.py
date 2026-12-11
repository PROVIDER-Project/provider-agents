import copy

import jsonschema
import pytest

from provider_agents.offis_agents.farmer_provider_agent import FarmerProviderAgent
from provider_agents.offis_agents.process_provider_agent import ProcessProviderAgent
from provider_agents.offis_agents.trader_provider_agent import TraderProviderAgent
from provider_agents.offis_agents.transport_provider_agent import TransportProviderAgent


@pytest.mark.parametrize(("agent_type", "role"), [
    (FarmerProviderAgent, "producer"), (ProcessProviderAgent, "processor"),
    (TraderProviderAgent, "wholesaler"), (TransportProviderAgent, "land_transport"),
])
@pytest.mark.parametrize("bad", [
    {"state": {"fixed_costs": -1.0}},
    {"state": {"input_cost_shares": {"energy": 2.0}}},
    {"state": {"unknown_field": 1.0}},
])
def test_a_rejected_step_leaves_the_state_unchanged(agent_type, role, bad):
    agent = agent_type()
    agent.setup({"role": role, "fixed_costs": 10.0})
    before = copy.deepcopy(agent.__dict__)
    with pytest.raises((ValueError, jsonschema.ValidationError)):
        agent.step(bad)
    assert agent.__dict__ == before
    agent.step({})
