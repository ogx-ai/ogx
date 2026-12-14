# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import sys
from types import ModuleType

# The oci provider dependency is only installed when the provider is enabled in a
# distribution, so stub the SDK (same pattern as tests/unit/providers/test_milvus_weights.py)
# to keep this factory test runnable in the default unit lane.
if "oci" not in sys.modules:
    _oci = ModuleType("oci")
    _oci.__path__ = []
    _generative_ai = ModuleType("oci.generative_ai")
    _generative_ai.__path__ = []
    _client_module = ModuleType("oci.generative_ai.generative_ai_client")
    _client_module.GenerativeAiClient = object
    _models_module = ModuleType("oci.generative_ai.models")
    _models_module.ModelCollection = object
    _config_module = ModuleType("oci.config")
    _config_module.DEFAULT_LOCATION = "DEFAULT"
    _config_module.DEFAULT_PROFILE = "DEFAULT"
    _config_module.from_file = lambda *args, **kwargs: {}
    _config_module.validate_config = lambda *args, **kwargs: None
    _signer_module = ModuleType("oci.signer")
    _signer_module.AbstractBaseSigner = object
    _signer_module.Signer = object
    _auth_module = ModuleType("oci.auth")
    _auth_module.__path__ = []
    _auth_signers_module = ModuleType("oci.auth.signers")
    _auth_signers_module.InstancePrincipalsSecurityTokenSigner = object
    _oci.config = _config_module
    _oci.generative_ai = _generative_ai
    _oci.signer = _signer_module
    _oci.auth = _auth_module
    _auth_module.signers = _auth_signers_module
    _generative_ai.generative_ai_client = _client_module
    _generative_ai.models = _models_module
    sys.modules["oci"] = _oci
    sys.modules["oci.config"] = _config_module
    sys.modules["oci.generative_ai"] = _generative_ai
    sys.modules["oci.generative_ai.generative_ai_client"] = _client_module
    sys.modules["oci.generative_ai.models"] = _models_module
    sys.modules["oci.signer"] = _signer_module
    sys.modules["oci.auth"] = _auth_module
    sys.modules["oci.auth.signers"] = _auth_signers_module

from ogx.providers.remote.inference.oci import get_adapter_impl
from ogx.providers.remote.inference.oci.config import OCIConfig
from ogx.providers.remote.inference.oci.oci import OCIInferenceAdapter


async def test_oci_factory_returns_initialized_adapter():
    config = OCIConfig(
        oci_auth_type="instance_principal",
        oci_region="us-ashburn-1",
        oci_compartment_id="ocid1.compartment.oc1::test",
    )
    adapter = await get_adapter_impl(config, {})
    assert isinstance(adapter, OCIInferenceAdapter)
