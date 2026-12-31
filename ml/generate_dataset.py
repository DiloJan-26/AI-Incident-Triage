"""Generate the balanced, scenario-grouped synthetic incident CSV."""

import argparse
import csv
from itertools import product
from pathlib import Path
from random import Random


SEED = 42
FIELDS = ("incident_id", "text", "category", "scenario_id", "split")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "synthetic_incidents.csv"

# Each scenario combines two descriptions with five scenario-specific observations.
# Related variants come from the same scenario and are assigned to the same split.
SCENARIOS = {
    "Network": {
        "dns-forwarder": (
            ("Clients time out while resolving hostnames through the branch DNS forwarder.",
             "The branch resolver drops DNS queries for names outside the local zone."),
            ("Direct IP connections still work.", "Cached DNS replies arrive normally.",
             "The upstream resolver never sees the requests.", "Packet captures show repeated UDP queries.",
             "A second DNS resolver answers the same queries."),
        ),
        "wan-loss": (
            ("Packet loss on the branch uplink interrupts calls between offices.",
             "WAN latency spikes and packet drops affect traffic leaving the branch."),
            ("Local calls remain clear.", "The link shows intermittent CRC errors.",
             "Ping loss starts at the provider hop.", "Backup routing restores site connectivity.",
             "The circuit drops packets during uploads."),
        ),
        "switch-trunk": (
            ("Switch ports on the replacement uplink drop tagged VLAN traffic.",
             "A VLAN stops reaching its gateway after the switches renegotiate the trunk."),
            ("The native VLAN remains reachable.", "The VLAN is missing from the allowed list.",
             "ARP requests never reach the router.", "Only clients on one access switch are affected.",
             "The switch reports an unexpected trunk configuration."),
        ),
        "vpn-routing": (
            ("The VPN tunnel stays up while packets to a remote subnet are dropped.",
             "Remote VPN clients lose connectivity to one subnet after a route change."),
            ("Other subnets are reachable through the tunnel.", "Traceroute stops at the VPN gateway.",
             "The routing table still points to the retired uplink.", "Return traffic uses a different gateway.",
             "New client sessions show the same routing failure."),
        ),
        "dhcp-exhaustion": (
            ("New clients cannot reach the gateway because the DHCP scope is exhausted.",
             "Workstations receive no DHCP lease when joining the office subnet."),
            ("Existing DHCP leases continue to work.", "Clients fall back to link-local addresses.",
             "Discover packets reach the DHCP server without a reply.", "The scope has no free IP addresses.",
             "The problem affects recently connected switch ports."),
        ),
        "wireless-roaming": (
            ("Handheld scanners lose connectivity while roaming between wireless access points.",
             "The wireless link drops packets when devices move between warehouse aisles."),
            ("Wired clients on the same subnet stay connected.", "Wi-Fi retransmissions increase near aisle ends.",
             "Devices remain associated with a distant access point.", "Roaming failures coincide with poor signal strength.",
             "Stationary scanners keep their connection."),
        ),
        "route-flap": (
            ("Routes to the secondary site flap and interrupt intersite connectivity.",
             "The edge router repeatedly withdraws the route to an office subnet."),
            ("The neighboring router resets its routing session.", "Traceroute alternates between two uplinks.",
             "Traffic loss coincides with changes to the routing table.", "The affected prefix disappears for seconds at a time.",
             "Local gateway traffic stays stable."),
        ),
        "path-mtu": (
            ("Large packets are dropped on the tunnel path while smaller pings succeed.",
             "Uploads across the site link stall when packets exceed the tunnel MTU."),
            ("Small replies cross the tunnel normally.", "Only flows carrying larger frames show retransmissions.",
             "The next hop does not return fragmentation feedback.", "The physical links report no outages.",
             "Connectivity drops only for traffic near the interface MTU."),
        ),
        "fiber-port": (
            ("The fiber uplink loses carrier and disconnects the adjoining switch.",
             "An optical interface flaps, causing intermittent packet loss on the uplink."),
            ("The switch reports low receive power.", "Ports on the same switch still exchange traffic.",
             "The standby uplink carries traffic after each link drop.", "Interface errors rise before the link goes down.",
             "Both switches record loss of signal on the fiber."),
        ),
        "address-conflict": (
            ("Two devices claim the same IP address and clients intermittently lose connectivity.",
             "The gateway ARP table alternates between two MAC addresses for one host."),
            ("The affected IP alternates between responding and timing out.", "The switch sees both clients on different ports.",
             "Other hosts on the subnet remain reachable.", "The DHCP lease overlaps a static IP assignment.",
             "Packet captures show conflicting ARP replies."),
        ),
    },
    "Database": {
        "write-lock": (
            ("A long-running SQL transaction locks invoice rows and blocks other writes.",
             "Updates to the invoice table time out while waiting for an open transaction."),
            ("Read-only queries still finish.", "The lock holder belongs to an overnight import.",
             "The waiting SQL sessions all target one table.", "Lock waits rise without a corresponding CPU spike.",
             "The oldest transaction is idle between statements."),
        ),
        "replica-delay": (
            ("Read queries return stale rows because the replica is behind the primary.",
             "The SQL read replica cannot replay transactions as quickly as they arrive."),
            ("Writes commit on the primary.", "Replication lag is visible in the log position.",
             "Stale results only occur on the replica.", "A large batch update precedes the replay backlog.",
             "Read queries on the primary return the latest values."),
        ),
        "index-regression": (
            ("SQL queries against the orders table slow down after an index change.",
             "The query planner switches from an index lookup to a full table scan."),
            ("Rows scanned per query increased sharply.", "Writes and commits remain within target latency.",
             "The query plan shows a sequential scan.", "Disk reads climb for order history queries.",
             "The slowdown affects filters on one column."),
        ),
        "connection-pool": (
            ("The SQL connection pool reaches its limit and new queries wait for a session.",
             "Workers cannot obtain a connection because transaction sessions are never returned to the pool."),
            ("Idle SQL sessions accumulate after each batch.", "Queries succeed when run over an existing connection.",
             "Connection checkout times out before a statement runs.", "The replica still accepts SQL connections.",
             "Pool counters show all sessions checked out."),
        ),
        "transaction-log": (
            ("Writes stop committing after the transaction log volume fills up.",
             "The SQL engine rejects inserts when it cannot extend its transaction log."),
            ("Read queries continue to return existing rows.", "An open transaction prevents log reuse.",
             "The data volume still has free space.", "Log growth stalled during the batch load.",
             "Insert errors report a full log volume."),
        ),
        "schema-migration": (
            ("Queries on the archive table fail because a migration omitted a required column.",
             "SQL statements referencing the new archive column return an unknown-column error."),
            ("Schema versions differ across instances.", "Queries on other tables work as expected.",
             "The migration history table shows a missing revision.", "The new column exists in the staging schema.",
             "The affected queries fail before scanning any rows."),
        ),
        "deadlock": (
            ("Concurrent inventory transactions deadlock while updating rows in opposite order.",
             "The SQL engine rolls back one inventory transaction after detecting a lock cycle."),
            ("Both statements hold locks on different rows.", "Single-worker updates complete normally.",
             "The deadlock report lists two update statements.", "Retrying the rolled-back transaction often succeeds.",
             "Failures cluster during simultaneous stock updates."),
        ),
        "temp-space": (
            ("Reporting queries fail when sorting rows exhausts the SQL temporary volume.",
             "A large SQL join spills to disk and runs out of temporary table space."),
            ("Short point queries still complete.", "The temporary volume fills only during reports.",
             "The query plan shows a disk-based sort.", "Transaction log capacity remains steady.",
             "Only wide date ranges trigger the failed sort."),
        ),
        "backup-contention": (
            ("SQL queries slow during the scheduled backup as storage read latency rises.",
             "The nightly table backup saturates disk throughput and delays queries."),
            ("Query latency recovers when the backup completes.", "Read queries are affected across several tables.",
             "The storage queue grows while backup pages are copied.", "There is no increase in row lock duration.",
             "The replica handles the same queries at normal latency."),
        ),
        "integrity-constraint": (
            ("The SQL engine rejects imported rows that reference missing parent records.",
             "An import transaction rolls back after a foreign key constraint fails."),
            ("Rows reference lookup values absent from the parent table.", "Unrelated writes continue to commit.",
             "The error names the constraint on the child table.", "The rejected batch writes zero rows.",
             "Validation finds the same missing parent records in the import file."),
        ),
    },
    "Security": {
        "failed-signins": (
            ("Identity audit logs show unusual failed sign-ins across many employee accounts.",
             "An authentication alert groups repeated login failures for unrelated user accounts."),
            ("The affected users report no sign-in attempts.", "Failures share a source absent from recent login history.",
             "The activity continues after business hours.", "Most attempts stop before the verification prompt.",
             "The failures are spread across applications using the same identity provider."),
        ),
        "unexpected-role": (
            ("An identity audit alert flags an unexpected admin role assignment to a service account.",
             "Audit records show privileged permissions granted outside the approved change window."),
            ("The account previously had read-only access.", "There is no change record for the elevated role.",
             "Several permission checks now succeed for the service account.", "The audit entry names an unrecognized operator account.",
             "The grant affects an account shared by scheduled jobs."),
        ),
        "unexpected-consent": (
            ("A user account grants mailbox access to an unapproved OAuth client.",
             "Identity audit logs flag unexpected OAuth consent for broad mailbox permissions."),
            ("The user does not recognize the client name.", "The client requested persistent access.",
             "The application is missing from the approved client catalog.", "The consent event follows an unusual sign-in.",
             "The grant is visible in the account audit history."),
        ),
        "endpoint-alert": (
            ("Endpoint protection flags a suspicious executable launched after a document was opened.",
             "A workstation generates a malware alert for an unsigned process started by a document viewer."),
            ("The executable was quarantined by the endpoint agent.", "The user does not recognize the attachment.",
             "Other workstations have not generated the same alert.", "The process launched from a temporary folder.",
             "Endpoint logs record the parent process and quarantine action."),
        ),
        "unfamiliar-signin": (
            ("An identity alert records successful account sign-ins from distant locations minutes apart.",
             "The audit trail shows an unfamiliar device accessing a user account after an ordinary login."),
            ("The user confirms only the first sign-in.", "The second device is not enrolled.",
             "There is no approved travel entry for the account.", "A new session token appears in the audit trail.",
             "The identity provider marks the newer login as high risk."),
        ),
        "unapproved-export": (
            ("Audit logs show an account exporting an unusual volume of restricted files.",
             "A data protection alert flags mass downloads by an account with recent permission changes."),
            ("The export falls outside the approved retention job.", "The account usually opens only a few files per day.",
             "The files came from multiple restricted folders.", "The audit log records an unfamiliar client for the downloads.",
             "The account owner reports no planned export."),
        ),
        "mfa-alert": (
            ("A user reports repeated verification prompts for account sign-ins they did not initiate.",
             "The identity provider flags multiple denied MFA requests for one account."),
            ("The account owner rejected all prompts.", "Identity logs show attempts outside the normal sign-in window.",
             "A previously unseen device is listed in the audit records.", "The prompts arrived within a few minutes.",
             "No authorized session was created during the alert window."),
        ),
        "mail-rule": (
            ("Mailbox audit logs show a new forwarding rule sending copies to an unapproved destination.",
             "An account alert flags an unexpected mail forwarding permission granted overnight."),
            ("The mailbox owner did not request forwarding.", "The destination is absent from the approved directory.",
             "A new device appears in the preceding sign-in events.", "The rule applies to all incoming mail.",
             "The forwarding change is recorded in the mailbox audit history."),
        ),
        "public-sharing": (
            ("An access audit flags a restricted folder after its permissions change to public sharing.",
             "A document store alert reports anonymous access enabled for a folder with restricted records."),
            ("The folder owner reports no approved sharing request.", "The access policy previously required named accounts.",
             "Audit records identify the permission change time.", "The exposure is limited to one shared folder.",
             "The policy review detected the new anonymous access grant."),
        ),
        "unexpected-key": (
            ("Audit logs show a new access key created for a rarely used privileged account.",
             "An identity alert flags a service account credential created outside the approved rotation window."),
            ("The previous credential remains active.", "The credential owner has no scheduled change.",
             "The access audit records an unfamiliar client.", "The account has access to a restricted workspace.",
             "The rotation inventory does not include the new credential."),
        ),
    },
    "Application": {
        "checkout-crash": (
            ("The checkout page returns HTTP 500 when the handler receives an empty delivery option.",
             "The checkout service throws an exception when a cart has no shipping selection."),
            ("The stack trace points to the request handler.", "Carts with a delivery option still submit successfully.",
             "The error first appeared in the latest release.", "The same request fails in a browser and an API client.",
             "The handler fails before calling the payment service."),
        ),
        "profile-validation": (
            ("The profile API rejects valid update requests after a release changed the validation schema.",
             "The profile form shows an error when it submits valid fields to the update handler."),
            ("Requests from the previous client version still succeed.", "The response points to an optional form field.",
             "The service log records a validation exception.", "The page loads normally before the form is submitted.",
             "The failure only affects users editing existing profiles."),
        ),
        "rendering-regression": (
            ("The dashboard page goes blank when a new frontend component fails during rendering.",
             "A browser exception prevents the dashboard from rendering the summary panel."),
            ("The error points to a missing property in the page component.", "The API returns a successful response.",
             "Only the latest frontend release shows the error.", "Opening other pages in the same browser works.",
             "The unhandled exception appears after the dashboard loads."),
        ),
        "upload-parser": (
            ("The document upload endpoint throws an exception when parsing a valid file with a long filename.",
             "The upload form reports a server error when the request handler parses certain filenames."),
            ("Shorter names succeed with the same file contents.", "The stack trace points to multipart parsing.",
             "The file size limit is not reached.", "The issue starts after the upload service release.",
             "The failed request never reaches the file storage step."),
        ),
        "feature-config": (
            ("A missing feature setting causes the new scheduling page to return an internal server error.",
             "The scheduling service throws an exception while reading a feature flag during startup."),
            ("The previous release opens the scheduling page successfully.", "The stack trace names a missing setting.",
             "Other pages continue to respond.", "The failure occurs only where the feature is enabled.",
             "The configuration error appears before the service handles its first request."),
        ),
        "receipt-format": (
            ("The receipt API returns an error when the response serializer encounters a missing currency format.",
             "The receipt page fails with a formatting exception after the service generates the order summary."),
            ("Orders in the default locale render normally.", "The error points to response generation.",
             "The latest release added locale-specific formatting.", "The order itself is saved successfully.",
             "The failure repeats with the same locale in a fresh browser."),
        ),
        "worker-crash": (
            ("The report service worker exits with an unhandled exception while generating a PDF.",
             "Report downloads show an internal server error when the export worker processes an empty report."),
            ("Reports with content still generate successfully.", "The stack trace points to the footer renderer.",
             "The failure started with a new export release.", "Retrying the request reproduces the same exception.",
             "The job fails before writing the output file."),
        ),
        "cart-cache": (
            ("The cart page shows an outdated item count because the update handler leaves a cached response in place.",
             "An API response stays stale after a cart update succeeds in the latest service release."),
            ("The update request succeeds without a server error.", "A fresh cart displays the correct item count.",
             "The page catches up when the cached response expires.", "The service logs record the changed quantity.",
             "The error affects the cart summary but not the checkout total."),
        ),
        "route-mapping": (
            ("The invoice download endpoint returns HTTP 404 because the latest release dropped its route mapping.",
             "The invoice page loads but its download request never reaches the service handler."),
            ("The previous release lists the route correctly.", "Other endpoints in the same API respond.",
             "The error appears before the download handler runs.", "The route is absent from the generated API schema.",
             "The frontend still sends the path used by the previous release."),
        ),
        "search-pagination": (
            ("The search page shows an error when the response contains an empty pagination cursor.",
             "The search handler throws an exception when the API receives a final-page request."),
            ("Sorting the first page works normally.", "The stack trace points to pagination code.",
             "The error appeared with the latest search release.", "Queries with results on a single page succeed.",
             "The failure occurs just as the client requests the end of the result list."),
        ),
    },
}


def generate_incidents():
    rng = Random(SEED)
    incidents = []
    for category, scenarios in SCENARIOS.items():
        evaluation_groups = set(rng.sample(sorted(scenarios), 2))
        for scenario_id, (descriptions, observations) in scenarios.items():
            split = "evaluation" if scenario_id in evaluation_groups else "train"
            for description, observation in product(descriptions, observations):
                incidents.append({
                    "text": f"{description} {observation}",
                    "category": category,
                    "scenario_id": scenario_id,
                    "split": split,
                })

    rng.shuffle(incidents)
    return [dict(incident_id=f"INC-{index:04d}", **row)
            for index, row in enumerate(incidents, start=1)]


def write_dataset(output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(generate_incidents())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    write_dataset(args.output)


if __name__ == "__main__":
    main()
