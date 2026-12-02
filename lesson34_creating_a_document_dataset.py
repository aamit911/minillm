import json
import os


# ============================================================
# LESSON 34: CREATING A DOCUMENT DATASET
# ============================================================

OUTPUT_FILE = "document_dataset.json"


# ============================================================
# 1. CREATE DOCUMENT DATASET
# ============================================================

documents = [

    {
        "id": "DOC001",
        "title": "Resetting Account Password",
        "category": "Account Management",
        "content": "Customers can reset their account password by selecting forgot password and following the instructions sent to their registered email address."
    },

    {
        "id": "DOC002",
        "title": "Tracking an Order",
        "category": "Order Management",
        "content": "Customers can track their orders using the tracking link available in the order confirmation email."
    },

    {
        "id": "DOC003",
        "title": "Late Delivery",
        "category": "Delivery",
        "content": "If an order arrives later than the expected delivery date, customers can contact customer support to request assistance."
    },

    {
        "id": "DOC004",
        "title": "Product Return Policy",
        "category": "Returns",
        "content": "Customers can return eligible products within the specified return period if the products meet the return conditions."
    },

    {
        "id": "DOC005",
        "title": "Refund Processing",
        "category": "Payments",
        "content": "Approved refunds are processed to the original payment method. Processing time depends on the bank or payment provider."
    },

    {
        "id": "DOC006",
        "title": "Payment Failure",
        "category": "Payments",
        "content": "If a payment fails but money is deducted from the bank account, the transaction status should be checked before attempting another payment."
    },

    {
        "id": "DOC007",
        "title": "Changing Delivery Address",
        "category": "Delivery",
        "content": "Customers may request a delivery address change before their order is dispatched, subject to order eligibility."
    },

    {
        "id": "DOC008",
        "title": "Product Warranty",
        "category": "Product Support",
        "content": "Products covered by warranty may qualify for repair or replacement according to the manufacturer's warranty terms."
    },

    {
        "id": "DOC009",
        "title": "Canceling an Order",
        "category": "Order Management",
        "content": "Customers can cancel eligible orders before shipment through the order management section."
    },

    {
        "id": "DOC010",
        "title": "Damaged Product Received",
        "category": "Product Support",
        "content": "Customers who receive damaged products should report the issue to customer support and provide photographs as evidence."
    },

    {
        "id": "DOC011",
        "title": "Updating Email Address",
        "category": "Account Management",
        "content": "Customers can update their registered email address through account settings after completing the required verification process."
    },

    {
        "id": "DOC012",
        "title": "Exchange a Product",
        "category": "Returns",
        "content": "Eligible products can be exchanged for another size or variant according to the exchange policy."
    },

    {
        "id": "DOC013",
        "title": "Order Not Received",
        "category": "Delivery",
        "content": "If tracking shows that an order was delivered but the customer has not received it, they should contact customer support for investigation."
    },

    {
        "id": "DOC014",
        "title": "Discount Coupons",
        "category": "Promotions",
        "content": "Customers can apply valid discount coupons during checkout to receive eligible promotional discounts."
    },

    {
        "id": "DOC015",
        "title": "Change Account Phone Number",
        "category": "Account Management",
        "content": "Customers can change their registered phone number through account settings after completing identity verification."
    }

]


# ============================================================
# 2. DISPLAY DOCUMENT DATASET
# ============================================================

print("=" * 70)
print("DOCUMENT DATASET")
print("=" * 70)

for document in documents:

    print("\nDocument ID:", document["id"])
    print("Title:", document["title"])
    print("Category:", document["category"])
    print("Content:", document["content"])


# ============================================================
# 3. CHECK DATASET SIZE
# ============================================================

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

print("Total documents:", len(documents))


# ============================================================
# 4. COUNT DOCUMENTS BY CATEGORY
# ============================================================

category_counts = {}

for document in documents:

    category = document["category"]

    category_counts[category] = (
        category_counts.get(category, 0) + 1
    )


print("\nDocuments by category:")

for category, count in category_counts.items():

    print(category, ":", count)


# ============================================================
# 5. VALIDATE DOCUMENT STRUCTURE
# ============================================================

required_fields = [
    "id",
    "title",
    "category",
    "content"
]

valid_documents = True

for document in documents:

    for field in required_fields:

        if field not in document or not document[field]:

            print(
                "Invalid document:",
                document.get("id", "UNKNOWN"),
                "Missing field:",
                field
            )

            valid_documents = False


print("\nDataset validation:", valid_documents)


# ============================================================
# 6. SAVE DATASET AS JSON
# ============================================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(
        documents,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\nDataset saved successfully:", OUTPUT_FILE)


# ============================================================
# 7. LOAD DATASET FROM JSON
# ============================================================

with open(OUTPUT_FILE, "r", encoding="utf-8") as file:

    loaded_documents = json.load(file)


print("\n" + "=" * 70)
print("DATASET LOADED")
print("=" * 70)

print("Loaded documents:", len(loaded_documents))

print(
    "First document:",
    loaded_documents[0]
)


# ============================================================
# 8. VERIFY SAVED DATASET
# ============================================================

print("\nDataset saved correctly:", documents == loaded_documents)

print("JSON file exists:", os.path.exists(OUTPUT_FILE))