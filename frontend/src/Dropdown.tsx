import * as Select from "@radix-ui/react-select";
import { Check, ChevronDown } from "lucide-react";
import "./dropdown.css";

type Props<T extends string> = {
  label: string;
  value: T;
  options: { value: T; text: string }[];
  onChange: (value: T) => void;
};

export function Dropdown<T extends string>({ label, value, options, onChange }: Props<T>) {
  return (
    <Select.Root value={value} onValueChange={onChange}>
      <Select.Trigger aria-label={label} className="choiceTrigger">
        <Select.Value />
        <Select.Icon asChild>
          <ChevronDown />
        </Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Content
          className="choiceMenu"
          position="popper"
          sideOffset={6}
          collisionPadding={12}
        >
          <Select.Viewport>
            {options.map((item) => (
              <Select.Item
                className="choiceItem"
                key={item.value}
                value={item.value}
                data-key={item.value}
              >
                <Select.ItemText>{item.text}</Select.ItemText>
                <Select.ItemIndicator>
                  <Check />
                </Select.ItemIndicator>
              </Select.Item>
            ))}
          </Select.Viewport>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  );
}
