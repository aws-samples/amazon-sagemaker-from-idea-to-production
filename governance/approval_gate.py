"""Model approval gate with two IAM roles: a data scientist and a governance officer.

The workshop CloudFormation stack (cfnsagemakerprojectsroles) creates both roles and
lets the Studio execution role assume them:

* **Data scientist** (``from-idea-to-prod-data-scientist-role``) may register, stage and
  tag model versions. IAM denies it ``UpdateModelPackage`` with
  ``ModelApprovalStatus=Approved`` and with the lifecycle stage ``production``.
* **Governance officer** (``from-idea-to-prod-governance-officer-role``) has none of
  these denies, so it's the only role that can approve a model version for deployment.

Setting the approval status is an ordinary ``UpdateModelPackage`` call, so the deny on
the calling role takes effect and the notebook can show it live.

If you run the workshop in your own account without the stack, the roles don't exist.
``resolve_role`` then returns ``None`` and the notebook approves with the execution role.
In the stack, ``ModelPackageGroupPrefix`` (``from-idea-to-prod-model-``) scopes what the
governance officer may approve, so the model package group must start with that prefix.
"""
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

DATA_SCIENTIST = "data-scientist"
GOVERNANCE_OFFICER = "governance-officer"

ROLE_NAMES = {
    DATA_SCIENTIST: "from-idea-to-prod-data-scientist-role",
    GOVERNANCE_OFFICER: "from-idea-to-prod-governance-officer-role",
}

_ACCESS_DENIED = ("AccessDenied", "AccessDeniedException")


def resolve_role(persona, iam_client=None):
    """Return the ARN of the role for ``persona``, or ``None`` if the notebook can't use it.

    ``None`` means the role doesn't exist, or the execution role may not read it, which
    is the case without the workshop stack."""
    iam_client = iam_client or boto3.client("iam")
    try:
        return iam_client.get_role(RoleName=ROLE_NAMES[persona])["Role"]["Arn"]
    except iam_client.exceptions.NoSuchEntityException:
        return None
    except ClientError as e:
        if e.response["Error"]["Code"] in _ACCESS_DENIED:
            return None
        raise


def assume_role(role_arn, persona, region=None, duration_seconds=900):
    """Assume ``role_arn`` and return a SageMaker client that acts as ``persona``."""
    credentials = boto3.client("sts").assume_role(
        RoleArn=role_arn, RoleSessionName=persona, DurationSeconds=duration_seconds
    )["Credentials"]
    session = boto3.Session(
        aws_access_key_id=credentials["AccessKeyId"],
        aws_secret_access_key=credentials["SecretAccessKey"],
        aws_session_token=credentials["SessionToken"],
        region_name=region,
    )
    print(f"Acting as {persona}: {session.client('sts').get_caller_identity()['Arn']}")
    return session.client("sagemaker")


def approve(sm_client, model_package_arn, approved_by):
    """Set ``ModelApprovalStatus=Approved`` and record who approved the version and when.

    Returns ``(True, "allowed")`` or ``(False, <AccessDenied message>)``. Other errors
    are raised, because only the IAM decision is part of the approval gate."""
    metadata = dict(
        sm_client.describe_model_package(ModelPackageName=model_package_arn)
        .get("CustomerMetadataProperties", {})
    )
    metadata["ApprovedBy"] = approved_by
    metadata["ApprovedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        sm_client.update_model_package(
            ModelPackageArn=model_package_arn,
            ModelApprovalStatus="Approved",
            ApprovalDescription=f"Approved for deployment by {approved_by}",
            CustomerMetadataProperties=metadata,
        )
        return True, "allowed"
    except ClientError as e:
        if e.response["Error"]["Code"] in _ACCESS_DENIED:
            return False, e.response["Error"]["Message"]
        raise
