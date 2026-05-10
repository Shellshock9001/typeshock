"""
Production-Grade Parser Tests -- Real-World API Schemas
========================================================

Every interface here is derived from REAL production TypeScript SDKs:
  - Stripe (stripe-node) -- PaymentIntent, Charge, Customer
  - GitHub (octokit)     -- PullRequest, Webhook, Issue
  - OpenAI (openai-node) -- ChatCompletion, FunctionCall
  - Kubernetes (client-node) -- V1Pod, V1Container, V1Deployment
  - Shopify (shopify-api) -- Product, Order, LineItem
  - Datadog (datadog-api-client) -- Monitor, Alert

These test the parser against the kind of deeply nested, union-heavy,
optional-laden interfaces that exist in real production codebases.

Author: Gustavo Flores (shellshock9001)
"""

import pytest
from typeshock.parser import parse_typescript_interface


class TestStripeSchemas:
    """Stripe payment processing -- the gold standard for complex APIs."""

    def test_payment_intent(self):
        """From stripe-node: Stripe.PaymentIntent"""
        schema = parse_typescript_interface("""
            interface PaymentIntent {
                id: string;
                object: "payment_intent";
                amount: number;
                amount_capturable: number;
                amount_received: number;
                currency: string;
                status: "requires_payment_method" | "requires_confirmation"
                      | "requires_action" | "processing" | "requires_capture"
                      | "canceled" | "succeeded";
                capture_method: "automatic" | "automatic_async" | "manual";
                confirmation_method: "automatic" | "manual";
                created: number;
                description: string | null;
                livemode: boolean;
                metadata: Record<string, string>;
                payment_method_types: string[];
                client_secret: string | null;
                last_payment_error?: {
                    code: string;
                    message: string;
                    type: "api_error" | "card_error" | "idempotency_error"
                        | "invalid_request_error";
                    param?: string;
                };
                shipping?: {
                    address: {
                        city: string | null;
                        country: string | null;
                        line1: string | null;
                        line2: string | null;
                        postal_code: string | null;
                        state: string | null;
                    };
                    name: string;
                    phone: string | null;
                };
            }
        """)
        props = schema["properties"]
        # Single-value literal: correctly parsed as 'literal', not 'enum'
        assert props["object"]["type"] == "literal"
        assert props["object"]["value"] == "payment_intent"
        assert props["status"]["type"] == "enum"
        assert len(props["status"]["values"]) == 7
        assert "succeeded" in props["status"]["values"]
        assert props["capture_method"]["type"] == "enum"
        assert props["description"]["nullable"] is True
        assert props["payment_method_types"]["type"] == "array"
        assert props["metadata"]["type"] == "object"
        assert "shipping" not in schema["required"]
        shipping = props["shipping"]
        assert shipping["type"] == "object"
        addr = shipping["properties"]["address"]
        assert addr["type"] == "object"
        assert addr["properties"]["city"]["nullable"] is True

    def test_charge(self):
        """From stripe-node: Stripe.Charge"""
        schema = parse_typescript_interface("""
            interface Charge {
                id: string;
                object: "charge";
                amount: number;
                amount_captured: number;
                amount_refunded: number;
                billing_details: {
                    address: {
                        city: string | null;
                        country: string | null;
                        line1: string | null;
                        line2: string | null;
                        postal_code: string | null;
                        state: string | null;
                    };
                    email: string | null;
                    name: string | null;
                    phone: string | null;
                };
                captured: boolean;
                created: number;
                currency: string;
                disputed: boolean;
                fraud_details?: {
                    stripe_report: "fraudulent" | null;
                    user_report: "safe" | "fraudulent" | null;
                };
                paid: boolean;
                refunded: boolean;
                status: "succeeded" | "pending" | "failed";
                outcome?: {
                    network_status: "approved_by_network" | "declined_by_network"
                                  | "not_sent_to_network" | "reversed_after_approval";
                    reason: string | null;
                    risk_level: "normal" | "elevated" | "highest" | "not_assessed";
                    risk_score: number;
                    seller_message: string | null;
                    type: "authorized" | "manual_review" | "issuer_declined"
                        | "blocked" | "invalid";
                };
            }
        """)
        props = schema["properties"]
        assert props["status"]["type"] == "enum"
        assert len(props["status"]["values"]) == 3
        billing = props["billing_details"]
        assert billing["properties"]["email"]["nullable"] is True
        assert props["captured"]["type"] == "boolean"
        outcome = props["outcome"]
        assert outcome["properties"]["risk_level"]["type"] == "enum"
        assert "not_assessed" in outcome["properties"]["risk_level"]["values"]


class TestGitHubSchemas:
    """GitHub REST API v3 -- deeply nested, heavily optional."""

    def test_pull_request(self):
        """From @octokit/types: PullRequest"""
        schema = parse_typescript_interface("""
            interface PullRequest {
                id: number;
                number: number;
                state: "open" | "closed";
                locked: boolean;
                title: string;
                body: string | null;
                created_at: string;
                updated_at: string;
                closed_at: string | null;
                merged_at: string | null;
                merge_commit_sha: string | null;
                draft: boolean;
                head: {
                    label: string;
                    ref: string;
                    sha: string;
                    user: {
                        login: string;
                        id: number;
                        avatar_url: string;
                        type: "User" | "Organization" | "Bot";
                        site_admin: boolean;
                    };
                    repo: {
                        id: number;
                        name: string;
                        full_name: string;
                        private: boolean;
                        owner: {
                            login: string;
                            id: number;
                            type: "User" | "Organization";
                        };
                        html_url: string;
                        default_branch: string;
                    };
                };
                base: {
                    label: string;
                    ref: string;
                    sha: string;
                };
                mergeable?: boolean;
                mergeable_state?: string;
                merged?: boolean;
                comments: number;
                review_comments: number;
                commits: number;
                additions: number;
                deletions: number;
                changed_files: number;
                labels: {
                    id: number;
                    name: string;
                    color: string;
                    description: string | null;
                    default: boolean;
                }[];
                requested_reviewers: {
                    login: string;
                    id: number;
                    type: "User" | "Bot";
                }[];
            }
        """)
        props = schema["properties"]
        assert props["state"]["type"] == "enum"
        assert set(props["state"]["values"]) == {"open", "closed"}
        assert props["body"]["nullable"] is True
        assert props["merged_at"]["nullable"] is True
        head = props["head"]
        assert head["type"] == "object"
        user = head["properties"]["user"]
        assert user["properties"]["type"]["type"] == "enum"
        assert "Bot" in user["properties"]["type"]["values"]
        repo = head["properties"]["repo"]
        owner = repo["properties"]["owner"]
        assert owner["type"] == "object"
        assert owner["properties"]["type"]["type"] == "enum"
        assert props["labels"]["type"] == "array"
        label_item = props["labels"]["items"]
        assert label_item["properties"]["description"]["nullable"] is True
        assert "mergeable" not in schema["required"]
        assert "id" in schema["required"]

    def test_webhook_event(self):
        """From GitHub Webhooks: WebhookEvent"""
        schema = parse_typescript_interface("""
            interface WebhookEvent {
                action: "opened" | "closed" | "reopened" | "edited"
                      | "assigned" | "unassigned" | "labeled" | "unlabeled"
                      | "synchronize" | "ready_for_review" | "converted_to_draft";
                sender: {
                    login: string;
                    id: number;
                    type: "User" | "Bot" | "Organization";
                };
                repository: {
                    id: number;
                    name: string;
                    full_name: string;
                    private: boolean;
                    fork: boolean;
                    language: string | null;
                    default_branch: string;
                    topics: string[];
                };
                organization?: {
                    login: string;
                    id: number;
                };
                installation?: {
                    id: number;
                    node_id: string;
                };
            }
        """)
        props = schema["properties"]
        assert props["action"]["type"] == "enum"
        assert len(props["action"]["values"]) == 11
        assert "synchronize" in props["action"]["values"]
        repo = props["repository"]
        assert repo["properties"]["language"]["nullable"] is True
        assert repo["properties"]["topics"]["type"] == "array"
        assert "organization" not in schema["required"]


class TestOpenAISchemas:
    """OpenAI API -- the interfaces every AI company uses."""

    def test_chat_completion(self):
        """From openai-node: ChatCompletion"""
        schema = parse_typescript_interface("""
            interface ChatCompletion {
                id: string;
                object: "chat.completion";
                created: number;
                model: string;
                choices: {
                    index: number;
                    message: {
                        role: "system" | "user" | "assistant" | "tool";
                        content: string | null;
                        tool_calls?: {
                            id: string;
                            type: "function";
                            function: {
                                name: string;
                                arguments: string;
                            };
                        }[];
                        refusal: string | null;
                    };
                    finish_reason: "stop" | "length" | "tool_calls"
                                 | "content_filter" | "function_call";
                    logprobs?: {
                        content: {
                            token: string;
                            logprob: number;
                            top_logprobs: {
                                token: string;
                                logprob: number;
                            }[];
                        }[] | null;
                    };
                }[];
                usage: {
                    prompt_tokens: number;
                    completion_tokens: number;
                    total_tokens: number;
                    prompt_tokens_details?: {
                        cached_tokens: number;
                    };
                    completion_tokens_details?: {
                        reasoning_tokens: number;
                    };
                };
                system_fingerprint: string | null;
            }
        """)
        props = schema["properties"]
        # Single-value literal: correctly parsed as 'literal', not 'enum'
        assert props["object"]["type"] == "literal"
        assert props["object"]["value"] == "chat.completion"
        choices = props["choices"]
        assert choices["type"] == "array"
        choice = choices["items"]
        msg = choice["properties"]["message"]
        assert msg["properties"]["role"]["type"] == "enum"
        assert "tool" in msg["properties"]["role"]["values"]
        assert msg["properties"]["content"]["nullable"] is True
        tool_calls = msg["properties"]["tool_calls"]
        assert tool_calls["type"] == "array"
        fn = tool_calls["items"]["properties"]["function"]
        assert fn["properties"]["name"]["type"] == "string"
        finish = choice["properties"]["finish_reason"]
        assert finish["type"] == "enum"
        assert "tool_calls" in finish["values"]
        usage = props["usage"]
        assert usage["properties"]["total_tokens"]["type"] == "number"
        assert "prompt_tokens_details" not in usage.get("required", [])
        assert props["system_fingerprint"]["nullable"] is True

    def test_embedding_response(self):
        """From openai-node: CreateEmbeddingResponse"""
        schema = parse_typescript_interface("""
            interface CreateEmbeddingResponse {
                object: "list";
                data: {
                    object: "embedding";
                    embedding: number[];
                    index: number;
                }[];
                model: string;
                usage: {
                    prompt_tokens: number;
                    total_tokens: number;
                };
            }
        """)
        props = schema["properties"]
        data = props["data"]
        assert data["type"] == "array"
        item = data["items"]
        assert item["properties"]["embedding"]["type"] == "array"
        assert item["properties"]["embedding"]["items"]["type"] == "number"


class TestKubernetesSchemas:
    """Kubernetes API -- the deepest nesting in production."""

    def test_pod_spec(self):
        """From @kubernetes/client-node: V1Pod (simplified)"""
        schema = parse_typescript_interface("""
            interface V1Pod {
                apiVersion: string;
                kind: "Pod";
                metadata: {
                    name: string;
                    namespace?: string;
                    labels?: Record<string, string>;
                    annotations?: Record<string, string>;
                    creationTimestamp?: string;
                    uid?: string;
                };
                spec: {
                    containers: {
                        name: string;
                        image: string;
                        command?: string[];
                        args?: string[];
                        ports?: {
                            containerPort: number;
                            protocol?: "TCP" | "UDP" | "SCTP";
                            name?: string;
                        }[];
                        env?: {
                            name: string;
                            value?: string;
                            valueFrom?: {
                                secretKeyRef?: {
                                    name: string;
                                    key: string;
                                    optional?: boolean;
                                };
                                configMapKeyRef?: {
                                    name: string;
                                    key: string;
                                };
                            };
                        }[];
                        resources?: {
                            limits?: Record<string, string>;
                            requests?: Record<string, string>;
                        };
                        readinessProbe?: {
                            httpGet?: {
                                path: string;
                                port: number;
                                scheme?: "HTTP" | "HTTPS";
                            };
                            initialDelaySeconds?: number;
                            periodSeconds?: number;
                        };
                        imagePullPolicy?: "Always" | "IfNotPresent" | "Never";
                    }[];
                    restartPolicy?: "Always" | "OnFailure" | "Never";
                    serviceAccountName?: string;
                    nodeSelector?: Record<string, string>;
                    tolerations?: {
                        key?: string;
                        operator?: "Exists" | "Equal";
                        value?: string;
                        effect?: "NoSchedule" | "PreferNoSchedule" | "NoExecute";
                        tolerationSeconds?: number;
                    }[];
                };
                status?: {
                    phase?: "Pending" | "Running" | "Succeeded" | "Failed" | "Unknown";
                    conditions?: {
                        type: string;
                        status: "True" | "False" | "Unknown";
                        lastTransitionTime?: string;
                        reason?: string;
                        message?: string;
                    }[];
                    podIP?: string;
                    hostIP?: string;
                    startTime?: string;
                };
            }
        """)
        props = schema["properties"]
        # Single-value literal: correctly parsed as 'literal', not 'enum'
        assert props["kind"]["type"] == "literal"
        assert props["kind"]["value"] == "Pod"
        meta = props["metadata"]
        assert "namespace" not in meta.get("required", [])
        assert meta["properties"]["labels"]["type"] == "object"
        spec = props["spec"]
        containers = spec["properties"]["containers"]
        assert containers["type"] == "array"
        c = containers["items"]
        assert c["properties"]["image"]["type"] == "string"
        ports = c["properties"]["ports"]
        assert ports["type"] == "array"
        assert ports["items"]["properties"]["protocol"]["type"] == "enum"
        assert "TCP" in ports["items"]["properties"]["protocol"]["values"]
        env = c["properties"]["env"]
        assert env["type"] == "array"
        pull = c["properties"]["imagePullPolicy"]
        assert pull["type"] == "enum"
        assert "IfNotPresent" in pull["values"]
        restart = spec["properties"]["restartPolicy"]
        assert restart["type"] == "enum"
        tolerations = spec["properties"]["tolerations"]
        assert tolerations["type"] == "array"
        tol = tolerations["items"]
        assert tol["properties"]["effect"]["type"] == "enum"
        status = props["status"]
        assert status["properties"]["phase"]["type"] == "enum"
        assert "Running" in status["properties"]["phase"]["values"]
        conds = status["properties"]["conditions"]
        assert conds["items"]["properties"]["status"]["type"] == "enum"


class TestShopifySchemas:
    """Shopify Storefront API -- e-commerce complexity."""

    def test_product(self):
        """From @shopify/shopify-api: Product"""
        schema = parse_typescript_interface("""
            interface Product {
                id: string;
                title: string;
                handle: string;
                description: string;
                descriptionHtml: string;
                vendor: string;
                productType: string;
                tags: string[];
                status: "ACTIVE" | "ARCHIVED" | "DRAFT";
                publishedAt: string | null;
                createdAt: string;
                updatedAt: string;
                options: {
                    id: string;
                    name: string;
                    position: number;
                    values: string[];
                }[];
                variants: {
                    id: string;
                    title: string;
                    sku: string | null;
                    barcode: string | null;
                    price: string;
                    compareAtPrice: string | null;
                    availableForSale: boolean;
                    inventoryQuantity: number;
                    weight?: number;
                    weightUnit?: "KILOGRAMS" | "GRAMS" | "POUNDS" | "OUNCES";
                    selectedOptions: {
                        name: string;
                        value: string;
                    }[];
                    image?: {
                        id: string;
                        url: string;
                        altText: string | null;
                        width: number;
                        height: number;
                    };
                }[];
                images: {
                    id: string;
                    url: string;
                    altText: string | null;
                    width: number;
                    height: number;
                }[];
                seo?: {
                    title: string | null;
                    description: string | null;
                };
            }
        """)
        props = schema["properties"]
        assert props["status"]["type"] == "enum"
        assert "DRAFT" in props["status"]["values"]
        assert props["tags"]["type"] == "array"
        variants = props["variants"]
        assert variants["type"] == "array"
        v = variants["items"]
        assert v["properties"]["sku"]["nullable"] is True
        assert v["properties"]["compareAtPrice"]["nullable"] is True
        wu = v["properties"]["weightUnit"]
        assert wu["type"] == "enum"
        assert "KILOGRAMS" in wu["values"]
        sel = v["properties"]["selectedOptions"]
        assert sel["type"] == "array"
        img = v["properties"]["image"]
        assert img["properties"]["altText"]["nullable"] is True
        seo = props["seo"]
        assert seo["properties"]["title"]["nullable"] is True
        assert "seo" not in schema["required"]


class TestDatadogSchemas:
    """Datadog monitoring API -- observability at scale."""

    def test_monitor(self):
        """From @datadog/datadog-api-client: Monitor"""
        schema = parse_typescript_interface("""
            interface Monitor {
                id: number;
                name: string;
                type: "composite" | "event alert" | "log alert" | "metric alert"
                    | "process alert" | "query alert" | "service check"
                    | "synthetics alert" | "trace-analytics alert";
                query: string;
                message: string;
                tags: string[];
                priority?: number;
                overall_state?: "Alert" | "Ignored" | "No Data" | "OK"
                              | "Skipped" | "Unknown" | "Warn";
                options: {
                    notify_no_data: boolean;
                    no_data_timeframe: number | null;
                    notify_audit: boolean;
                    timeout_h: number | null;
                    renotify_interval: number | null;
                    escalation_message: string;
                    include_tags: boolean;
                    require_full_window?: boolean;
                    new_host_delay?: number;
                    evaluation_delay?: number;
                    thresholds: {
                        critical: number;
                        warning?: number;
                        ok?: number;
                        critical_recovery?: number;
                        warning_recovery?: number;
                    };
                };
                created: string;
                modified: string;
                creator: {
                    email: string;
                    handle: string;
                    name: string | null;
                };
            }
        """)
        props = schema["properties"]
        assert props["type"]["type"] == "enum"
        assert len(props["type"]["values"]) == 9
        assert "metric alert" in props["type"]["values"]
        state = props["overall_state"]
        assert state["type"] == "enum"
        assert "No Data" in state["values"]
        opts = props["options"]
        assert opts["properties"]["notify_no_data"]["type"] == "boolean"
        assert opts["properties"]["no_data_timeframe"]["nullable"] is True
        thresholds = opts["properties"]["thresholds"]
        assert thresholds["properties"]["critical"]["type"] == "number"
        assert "warning" not in thresholds.get("required", [])
        assert props["creator"]["properties"]["name"]["nullable"] is True


class TestEdgeCaseStress:
    """Stress tests for parser robustness with pathological inputs."""

    def test_ten_level_nesting(self):
        """10 levels deep -- tests recursive descent stack."""
        schema = parse_typescript_interface("""
            interface Deep {
                l1: {
                    l2: {
                        l3: {
                            l4: {
                                l5: {
                                    l6: {
                                        l7: {
                                            l8: {
                                                l9: {
                                                    l10: string;
                                                };
                                            };
                                        };
                                    };
                                };
                            };
                        };
                    };
                };
            }
        """)
        node = schema["properties"]["l1"]
        for i in range(2, 11):
            node = node["properties"][f"l{i}"]
        assert node["type"] == "string"

    def test_wide_enum_20_values(self):
        """20-value enum -- tests enum accumulation."""
        schema = parse_typescript_interface("""
            interface HttpStatus {
                code: "100" | "101" | "200" | "201" | "202" | "204"
                    | "301" | "302" | "304" | "307" | "308"
                    | "400" | "401" | "403" | "404" | "405" | "409"
                    | "500" | "502" | "503";
            }
        """)
        assert len(schema["properties"]["code"]["values"]) == 20

    def test_array_of_objects_with_nested_arrays(self):
        """Matrix-like structure: array of objects containing arrays."""
        schema = parse_typescript_interface("""
            interface Dataset {
                name: string;
                tables: {
                    tableName: string;
                    columns: {
                        name: string;
                        type: "string" | "number" | "boolean" | "date";
                        nullable: boolean;
                        constraints: string[];
                    }[];
                    indexes: {
                        name: string;
                        columns: string[];
                        unique: boolean;
                    }[];
                    rowCount: number;
                }[];
            }
        """)
        tables = schema["properties"]["tables"]
        assert tables["type"] == "array"
        cols = tables["items"]["properties"]["columns"]
        assert cols["type"] == "array"
        assert cols["items"]["properties"]["type"]["type"] == "enum"
        assert len(cols["items"]["properties"]["type"]["values"]) == 4
        idx = tables["items"]["properties"]["indexes"]
        assert idx["type"] == "array"
        assert idx["items"]["properties"]["columns"]["type"] == "array"

    def test_mixed_optional_nullable_nested(self):
        """Every field is either optional, nullable, or both."""
        schema = parse_typescript_interface("""
            interface Fragile {
                a?: string;
                b: string | null;
                c?: string | null;
                d?: {
                    e?: number;
                    f: number | null;
                    g?: {
                        h?: boolean;
                    };
                };
            }
        """)
        props = schema["properties"]
        assert props["a"].get("optional") is True
        assert props["b"]["nullable"] is True
        assert props["c"]["nullable"] is True
        assert props["c"].get("optional") is True
        assert "a" not in schema["required"]
        assert "b" in schema["required"]
        d = props["d"]
        assert d["properties"]["f"]["nullable"] is True
