import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-bold tracking-wide",
  {
    variants: {
      variant: {
        bull: "bg-[#5BC8C4]/18 text-[#5BC8C4] border border-[#5BC8C4]/40",
        neutral: "bg-[#D9A94F]/18 text-[#D9A94F] border border-[#D9A94F]/40",
        bear: "bg-[#F07868]/18 text-[#F07868] border border-[#F07868]/40",
        outline: "border border-[var(--mp-border)] text-[var(--mp-muted)]",
      },
    },
    defaultVariants: {
      variant: "outline",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
